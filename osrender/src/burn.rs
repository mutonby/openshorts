//! `osrender burn <spec.json>`: the hook + captions (+ free-plan mark) pass
//! of a finished clip, on the card.
//!
//! Also exports the burn primitives (`BurnPlan`, `Static`, `AssState`,
//! `BurnKernels`, `EncoderWorker`, etc.) so `main.rs` can fuse reframe + hook +
//! captions + watermark + audio mux into ONE single NVDEC pass with parallel
//! multi-output NVENC threads.

use crate::ass::{AssImage, Subtitles};
use crate::{av, ck, cs, fail, pick_cuda, send_packet, CuPtr, Cuda, DRAIN_WAITS};
use ffmpeg_sys_next as ff;
use serde::Deserialize;
use std::ffi::{c_int, c_void};
use std::io::Write;
use std::ptr::{null, null_mut};
use std::sync::mpsc::{sync_channel, SyncSender};
use std::thread::JoinHandle;

#[derive(Deserialize)]
pub(crate) struct Spec {
    input: String,
    hook: Option<StaticSpec>,
    ass: Option<AssSpec>,
    mark: Option<StaticSpec>,
    outputs: Vec<OutSpec>,
    #[serde(default)]
    encoder: Vec<(String, String)>,
    #[serde(default)]
    threads: i32,
    /// Width of FFmpeg's x86 overlay row routine (see ov_chroma).
    #[serde(default = "default_simd")]
    overlay_simd: i32,
}

#[derive(Deserialize)]
pub(crate) struct BurnPlan {
    pub(crate) hook: Option<StaticSpec>,
    pub(crate) ass: Option<AssSpec>,
    pub(crate) mark: Option<StaticSpec>,
    pub(crate) outputs: Vec<OutSpec>,
    #[serde(default)]
    pub(crate) encoder: Vec<(String, String)>,
    #[serde(default = "default_simd")]
    pub(crate) overlay_simd: i32,
}

pub(crate) fn default_simd() -> i32 {
    16
}

#[derive(Deserialize)]
pub(crate) struct StaticSpec {
    /// A NUT file holding one yuva420p rawvideo picture (legacy / byte-exact path).
    #[serde(default)]
    pub(crate) planes: Option<String>,
    /// Optional PNG path converted in-process via libswscale (avoids spawning ffmpeg).
    #[serde(default)]
    pub(crate) image: Option<String>,
    /// Target width when scaling `image` (keeps aspect ratio; 0 = original size).
    #[serde(default)]
    pub(crate) scale_w: Option<i32>,
    /// Alpha multiplier (e.g. 0.85 for watermark) when loading `image`.
    #[serde(default)]
    pub(crate) opacity: Option<f32>,
    pub(crate) x: i32,
    pub(crate) y: i32,
    /// Drawn while 0 <= t <= until (overlay's enable='between(t,0,until)').
    pub(crate) until: Option<f64>,
}

#[derive(Deserialize)]
pub(crate) struct AssSpec {
    pub(crate) file: String,
    pub(crate) fonts_dir: String,
}

#[derive(Deserialize)]
pub(crate) struct OutSpec {
    pub(crate) path: String,
    pub(crate) stage: String,
    #[serde(default)]
    pub(crate) raw: bool,
}

#[derive(Clone, Copy, PartialEq, Eq, PartialOrd, Ord)]
pub(crate) enum Stage {
    Clean = 0,
    Hook = 1,
    Ass = 2,
    Mark = 3,
}

pub(crate) struct BurnKernels {
    pub(crate) ov_luma: *mut c_void,
    pub(crate) ov_chroma: *mut c_void,
    pub(crate) ass_luma: *mut c_void,
    pub(crate) ass_chroma: *mut c_void,
}

impl BurnKernels {
    pub(crate) unsafe fn load(cu: &Cuda) -> BurnKernels {
        let ptx = cs(include_str!("burn_kernels.ptx"));
        let mut module = null_mut();
        ck((cu.module_load)(&mut module, ptx.as_ptr() as *const c_void), "burn module");
        let k = |name: &str| {
            let mut f = null_mut();
            ck((cu.get_function)(&mut f, module, cs(name).as_ptr()), name);
            f
        };
        BurnKernels {
            ov_luma: k("ov_luma"),
            ov_chroma: k("ov_chroma"),
            ass_luma: k("ass_luma"),
            ass_chroma: k("ass_chroma"),
        }
    }
}

/// A static overlay on the card: Y and A planes share `pitch`, U and V `cpitch`.
pub(crate) struct Static {
    pub(crate) y: CuPtr,
    pub(crate) a: CuPtr,
    pub(crate) u: CuPtr,
    pub(crate) v: CuPtr,
    pub(crate) pitch: i32,
    pub(crate) cpitch: i32,
    pub(crate) w: i32,
    pub(crate) h: i32,
    pub(crate) x: i32,
    pub(crate) y0: i32,
    pub(crate) until: Option<f64>,
}

/// burn_kernels.cu `AssImg`.
#[repr(C)]
#[derive(Clone, Copy)]
struct AssImg {
    x0: i32,
    y0: i32,
    w: i32,
    h: i32,
    stride: i32,
    off: u32,
    alpha: u32,
    y: i32,
    u: i32,
    v: i32,
}

/// The current frame's caption images on the card, and the boxes they cover.
pub(crate) struct AssState {
    subs: Subtitles,
    imgs: CuPtr,
    imgs_cap: usize,
    mask: CuPtr,
    mask_cap: usize,
    table_buf: Vec<AssImg>,
    masks_buf: Vec<u8>,
    n: i32,
    luma: [i32; 4],
    chroma: [i32; 4],
    coef: (f64, f64),
    initialized: bool,
}

impl AssState {
    pub(crate) unsafe fn new(cu: &Cuda, file: &str, fonts_dir: &str, fw: i32, fh: i32,
                             coef: (f64, f64)) -> AssState {
        let subs = Subtitles::open(file, fonts_dir, fw, fh).unwrap_or_else(|e| fail(&e));
        // Pre-allocate upfront so zero cuMemAlloc/cuMemFree happens in the frame loop.
        let imgs_cap = 16 * 1024;
        let mask_cap = 2 * 1024 * 1024;
        let imgs = cu.alloc(imgs_cap);
        let mask = cu.alloc(mask_cap);
        AssState {
            subs,
            imgs,
            imgs_cap,
            mask,
            mask_cap,
            table_buf: Vec::with_capacity(256),
            masks_buf: Vec::with_capacity(256 * 1024),
            n: 0,
            luma: [0; 4],
            chroma: [0; 4],
            coef,
            initialized: false,
        }
    }

    /// Upload this frame's images (only when libass says they changed).
    pub(crate) unsafe fn update(&mut self, cu: &Cuda, now_ms: i64, fw: i32, fh: i32) {
        let (mut img, changed) = self.subs.render(now_ms);
        if !changed && self.initialized {
            return;
        }
        self.initialized = true;
        self.table_buf.clear();
        self.masks_buf.clear();
        let (mut lx0, mut ly0, mut lx1, mut ly1) = (i32::MAX, i32::MAX, i32::MIN, i32::MIN);
        while !img.is_null() {
            let im: &AssImage = &*img;
            img = im.next;
            let a = 255 - (im.color & 0xff);
            // ff_blend_mask: clip to the frame, skip what is left empty or clear.
            let (mut x0, mut w, mut xm0) = (im.dst_x, im.w, 0);
            if x0 < 0 {
                xm0 = -x0;
                w += x0;
                x0 = 0;
            }
            if x0 + w > fw {
                w = fw - x0;
            }
            let (mut y0, mut h, mut ym0) = (im.dst_y, im.h, 0);
            if y0 < 0 {
                ym0 = -y0;
                h += y0;
                y0 = 0;
            }
            if y0 + h > fh {
                h = fh - y0;
            }
            if w <= 0 || h <= 0 || a == 0 {
                continue;
            }
            let rgb = [(im.color >> 24) as u8, (im.color >> 16) as u8, (im.color >> 8) as u8];
            let (yy, uu, vv) = draw_color(rgb, self.coef);
            let off = self.masks_buf.len() as u32;
            for r in 0..h {
                let src = im.bitmap.add(((ym0 + r) * im.stride + xm0) as usize);
                self.masks_buf.extend_from_slice(std::slice::from_raw_parts(src, w as usize));
            }
            self.table_buf.push(AssImg {
                x0, y0, w, h, stride: w, off,
                alpha: (0x10307 * a + 0x3) >> 8,
                y: yy, u: uu, v: vv,
            });
            lx0 = lx0.min(x0);
            ly0 = ly0.min(y0);
            lx1 = lx1.max(x0 + w);
            ly1 = ly1.max(y0 + h);
        }
        self.n = self.table_buf.len() as i32;
        if self.n == 0 {
            return;
        }
        let tbytes = self.table_buf.len() * std::mem::size_of::<AssImg>();
        if tbytes > self.imgs_cap {
            (cu.free)(self.imgs);
            self.imgs_cap = tbytes.max(4096) * 2;
            self.imgs = cu.alloc(self.imgs_cap);
        }
        if self.masks_buf.len() > self.mask_cap {
            (cu.free)(self.mask);
            self.mask_cap = self.masks_buf.len().max(1 << 16) * 2;
            self.mask = cu.alloc(self.mask_cap);
        }
        ck((cu.htod)(self.imgs, self.table_buf.as_ptr() as *const c_void, tbytes), "upload captions");
        ck((cu.htod)(self.mask, self.masks_buf.as_ptr() as *const c_void, self.masks_buf.len()), "upload captions");
        self.luma = [lx0, ly0, lx1 - lx0, ly1 - ly0];
        let (cx0, cy0, cx1, cy1) = (lx0 >> 1, ly0 >> 1, (lx1 - 1) >> 1, (ly1 - 1) >> 1);
        self.chroma = [cx0, cy0, cx1 - cx0 + 1, cy1 - cy0 + 1];
    }

    pub(crate) unsafe fn draw(&self, cu: &Cuda, k: &BurnKernels, f: *mut ff::AVFrame) {
        if self.n == 0 {
            return;
        }
        let (mut imgs, mut n, mut mask) = (self.imgs, self.n, self.mask);
        let (mut d, mut dp) = ((*f).data[0] as CuPtr, (*f).linesize[0]);
        let [mut bx, mut by, mut bw, mut bh] = self.luma;
        cu.run(k.ass_luma, bw, bh, &mut args!(d, dp, bx, by, bw, bh, imgs, n, mask));
        let (mut duv, mut dpc) = ((*f).data[1] as CuPtr, (*f).linesize[1]);
        let [mut cx, mut cy, mut cw, mut ch] = self.chroma;
        cu.run(k.ass_chroma, cw, ch, &mut args!(duv, dpc, cx, cy, cw, ch, imgs, n, mask));
    }
}

/// Thread-safe raw pointer wrapper for passing FFmpeg structs across threads.
struct SendPtr<T>(*mut T);
unsafe impl<T> Send for SendPtr<T> {}
impl<T> SendPtr<T> {
    fn get(self) -> *mut T { self.0 }
}

enum EncMsg {
    Video(SendPtr<ff::AVFrame>),
    Audio(SendPtr<ff::AVPacket>),
}

/// Dedicated NVENC encoder + MP4 muxer thread so multiple outputs (e.g. clean +
/// watermarked) run simultaneously across dual NVENC engines and overlap with
/// NVDEC decode + CUDA composition on the main thread.
pub(crate) struct OutputSink {
    pub(crate) stage: Stage,
    raw: Option<std::fs::File>,
    tx: Option<SyncSender<EncMsg>>,
    handle: Option<JoinHandle<()>>,
}

pub(crate) struct AudioSource {
    pub(crate) codecpar: *const ff::AVCodecParameters,
    pub(crate) time_base: ff::AVRational,
    pub(crate) a_off: i64,
    pub(crate) packets: Vec<*mut ff::AVPacket>,
}

/// Pre-load all audio packets from an audio file (e.g. pre-normalized m4a) so
/// every output encoder thread can mux them directly with +faststart.
pub(crate) unsafe fn load_audio_file(path: &str) -> Option<AudioSource> {
    let mut ictx: *mut ff::AVFormatContext = null_mut();
    if ff::avformat_open_input(&mut ictx, cs(path).as_ptr(), null(), null_mut()) < 0 {
        return None;
    }
    if ff::avformat_find_stream_info(ictx, null_mut()) < 0 {
        ff::avformat_close_input(&mut ictx);
        return None;
    }
    let aidx = ff::av_find_best_stream(ictx, ff::AVMediaType::AVMEDIA_TYPE_AUDIO, -1, -1, null_mut(), 0);
    if aidx < 0 {
        ff::avformat_close_input(&mut ictx);
        return None;
    }
    let st = *(*ictx).streams.add(aidx as usize);
    let par = ff::avcodec_parameters_alloc();
    av(ff::avcodec_parameters_copy(par, (*st).codecpar), "copy audio params");
    let tb = (*st).time_base;
    let start = if (*ictx).start_time != ff::AV_NOPTS_VALUE { (*ictx).start_time } else { 0 };
    let usec = ff::AVRational { num: 1, den: 1_000_000 };
    let a_off = ff::av_rescale_q(start, usec, tb);

    let mut packets = Vec::new();
    let pkt = ff::av_packet_alloc();
    while ff::av_read_frame(ictx, pkt) >= 0 {
        if (*pkt).stream_index == aidx {
            let c = ff::av_packet_clone(pkt);
            if (*c).pts != ff::AV_NOPTS_VALUE {
                (*c).pts -= a_off;
            }
            if (*c).dts != ff::AV_NOPTS_VALUE {
                (*c).dts -= a_off;
            }
            (*c).pos = -1;
            packets.push(c);
        }
        ff::av_packet_unref(pkt);
    }
    let mut p = pkt;
    ff::av_packet_free(&mut p);
    ff::avformat_close_input(&mut ictx);
    Some(AudioSource { codecpar: par, time_base: tb, a_off: 0, packets })
}

pub(crate) struct OutputInit {
    pub(crate) path: String,
    pub(crate) stage: Stage,
    pub(crate) raw: bool,
    pub(crate) fw: i32,
    pub(crate) fh: i32,
    pub(crate) enc_tb: ff::AVRational,
    pub(crate) fr: ff::AVRational,
    pub(crate) sar: ff::AVRational,
    pub(crate) color_range: ff::AVColorRange,
    pub(crate) color_space: ff::AVColorSpace,
    pub(crate) color_primaries: ff::AVColorPrimaries,
    pub(crate) color_trc: ff::AVColorTransferCharacteristic,
    pub(crate) chroma_loc: ff::AVChromaLocation,
    pub(crate) encoder: Vec<(String, String)>,
    pub(crate) audio_par: *const ff::AVCodecParameters,
    pub(crate) audio_tb: ff::AVRational,
}

impl OutputSink {
    pub(crate) unsafe fn open(
        cfg: OutputInit,
        frames_ref: *mut ff::AVBufferRef,
        cuda_ctx: *mut c_void,
        ctx_push: unsafe extern "C" fn(*mut c_void) -> c_int,
    ) -> OutputSink {
        if cfg.raw {
            let f = std::fs::File::create(&cfg.path)
                .unwrap_or_else(|e| fail(&format!("{}: {e}", cfg.path)));
            return OutputSink { stage: cfg.stage, raw: Some(f), tx: None, handle: None };
        }

        let enc = ff::avcodec_find_encoder_by_name(cs("h264_nvenc").as_ptr());
        if enc.is_null() {
            fail("h264_nvenc not available");
        }
        let ectx = ff::avcodec_alloc_context3(enc);
        (*ectx).width = cfg.fw;
        (*ectx).height = cfg.fh;
        (*ectx).time_base = cfg.enc_tb;
        (*ectx).framerate = cfg.fr;
        (*ectx).pix_fmt = ff::AVPixelFormat::AV_PIX_FMT_CUDA;
        (*ectx).sample_aspect_ratio = cfg.sar;
        (*ectx).color_range = cfg.color_range;
        (*ectx).colorspace = cfg.color_space;
        (*ectx).color_primaries = cfg.color_primaries;
        (*ectx).color_trc = cfg.color_trc;
        (*ectx).chroma_sample_location = cfg.chroma_loc;
        (*ectx).bit_rate = 0;
        (*ectx).hw_frames_ctx = ff::av_buffer_ref(frames_ref);

        let mut octx: *mut ff::AVFormatContext = null_mut();
        av(ff::avformat_alloc_output_context2(&mut octx, null(), null(), cs(&cfg.path).as_ptr()), "output");
        if (*(*octx).oformat).flags & ff::AVFMT_GLOBALHEADER as c_int != 0 {
            (*ectx).flags |= ff::AV_CODEC_FLAG_GLOBAL_HEADER as c_int;
        }
        let mut eopts: *mut ff::AVDictionary = null_mut();
        for (k, v) in &cfg.encoder {
            ff::av_dict_set(&mut eopts, cs(k).as_ptr(), cs(v).as_ptr(), 0);
        }
        av(ff::avcodec_open2(ectx, enc, &mut eopts), "open encoder");
        ff::av_dict_free(&mut eopts);

        let vst = ff::avformat_new_stream(octx, null());
        av(ff::avcodec_parameters_from_context((*vst).codecpar, ectx), "stream params");
        (*vst).time_base = cfg.enc_tb;

        let mut ast = null_mut();
        if !cfg.audio_par.is_null() {
            ast = ff::avformat_new_stream(octx, null());
            av(ff::avcodec_parameters_copy((*ast).codecpar, cfg.audio_par), "audio params");
            (*(*ast).codecpar).codec_tag = 0;
            (*ast).time_base = cfg.audio_tb;
        }
        av(ff::avio_open(&mut (*octx).pb, cs(&cfg.path).as_ptr(), ff::AVIO_FLAG_WRITE as c_int), "open output file");
        let mut mopts: *mut ff::AVDictionary = null_mut();
        ff::av_dict_set(&mut mopts, cs("movflags").as_ptr(), cs("+faststart").as_ptr(), 0);
        av(ff::avformat_write_header(octx, &mut mopts), "write header");
        ff::av_dict_free(&mut mopts);

        let (tx, rx) = sync_channel::<EncMsg>(16);
        let ectx_p = SendPtr(ectx);
        let octx_p = SendPtr(octx);
        let vst_p = SendPtr(vst);
        let ast_p = SendPtr(ast);
        let audio_tb = cfg.audio_tb;
        let ctx_p = SendPtr(cuda_ctx);

        let handle = std::thread::spawn(move || {
            let ectx = ectx_p.get();
            let octx = octx_p.get();
            let vst = vst_p.get();
            let ast = ast_p.get();
            ck(ctx_push(ctx_p.get()), "encoder thread ctx_push");
            let opkt = ff::av_packet_alloc();
            let drain = |flush: bool| {
                if flush {
                    ff::avcodec_send_frame(ectx, null());
                }
                loop {
                    let r = ff::avcodec_receive_packet(ectx, opkt);
                    if r < 0 {
                        av(r, "encode");
                        break;
                    }
                    ff::av_packet_rescale_ts(opkt, (*ectx).time_base, (*vst).time_base);
                    (*opkt).stream_index = (*vst).index;
                    av(ff::av_interleaved_write_frame(octx, opkt), "write");
                }
            };
            while let Ok(msg) = rx.recv() {
                match msg {
                    EncMsg::Video(fp) => {
                        let mut f = fp.0;
                        av(ff::avcodec_send_frame(ectx, f), "encode");
                        ff::av_frame_free(&mut f);
                        drain(false);
                    }
                    EncMsg::Audio(ap) => {
                        let mut c = ap.0;
                        if !ast.is_null() {
                            ff::av_packet_rescale_ts(c, audio_tb, (*ast).time_base);
                            (*c).stream_index = (*ast).index;
                            av(ff::av_interleaved_write_frame(octx, c), "write audio");
                        }
                        ff::av_packet_free(&mut c);
                    }
                }
            }
            drain(true);
            av(ff::av_write_trailer(octx), "trailer");
            ff::avio_closep(&mut (*octx).pb);
            let mut p = opkt;
            ff::av_packet_free(&mut p);
        });

        OutputSink { stage: cfg.stage, raw: None, tx: Some(tx), handle: Some(handle) }
    }

    pub(crate) unsafe fn send_video(&mut self, cu: &Cuda, f: *mut ff::AVFrame) {
        if let Some(raw) = self.raw.as_mut() {
            write_raw(cu, f, raw);
            return;
        }
        if let Some(tx) = self.tx.as_ref() {
            let cloned = ff::av_frame_clone(f);
            if cloned.is_null() {
                fail("av_frame_clone failed");
            }
            tx.send(EncMsg::Video(SendPtr(cloned))).unwrap_or_else(|_| fail("encoder thread died"));
        }
    }

    pub(crate) unsafe fn send_audio_packet(&self, pkt: *const ff::AVPacket, a_off: i64) {
        if let Some(tx) = self.tx.as_ref() {
            let c = ff::av_packet_clone(pkt);
            if c.is_null() {
                fail("av_packet_clone failed");
            }
            if (*c).pts != ff::AV_NOPTS_VALUE {
                (*c).pts -= a_off;
            }
            if (*c).dts != ff::AV_NOPTS_VALUE {
                (*c).dts -= a_off;
            }
            (*c).pos = -1;
            tx.send(EncMsg::Audio(SendPtr(c))).unwrap_or_else(|_| fail("encoder thread died"));
        }
    }

    pub(crate) fn finish(mut self) {
        drop(self.tx.take());
        if let Some(h) = self.handle.take() {
            h.join().unwrap_or_else(|_| fail("encoder thread panicked"));
        }
    }
}

pub(crate) fn main(spec_path: &str) -> usize {
    let spec: Spec = serde_json::from_str(
        &std::fs::read_to_string(spec_path).unwrap_or_else(|e| fail(&format!("spec: {e}"))),
    )
    .unwrap_or_else(|e| fail(&format!("spec: {e}")));
    if spec.outputs.is_empty() {
        fail("spec has no outputs");
    }
    unsafe { run(&spec) }
}

pub(crate) fn stage_of(s: &str) -> Stage {
    match s {
        "clean" => Stage::Clean,
        "hook" => Stage::Hook,
        "ass" => Stage::Ass,
        "mark" => Stage::Mark,
        _ => fail(&format!("unknown stage {s}")),
    }
}

/// Luma coefficients (cr, cb) as libavutil's `av_csp_luma_coeffs_from_avcsp`
/// gives them (AVR(d) = { (int)(d * 100000), 100000 }), for the colour space
/// FFmpeg's drawing code assumes: unspecified is BT.601.
pub(crate) fn luma_coefficients(csp: ff::AVColorSpace) -> (f64, f64) {
    use ff::AVColorSpace::*;
    let r = |d: f64| ((d * 100000.0) as i32) as f64 / 100000.0;
    match csp {
        AVCOL_SPC_UNSPECIFIED | AVCOL_SPC_SMPTE170M | AVCOL_SPC_BT470BG => (r(0.299), r(0.114)),
        AVCOL_SPC_BT709 => (r(0.2126), r(0.0722)),
        _ => fail("colour space not supported by the GPU burn"),
    }
}

/// ff_draw_color for an 8-bit, limited-range YUV picture.
fn draw_color(rgb: [u8; 3], coef: (f64, f64)) -> (i32, i32, i32) {
    let (cr, cb) = coef;
    let cg = 1.0 - cb - cr;
    let bscale = 0.5 / (cb - 1.0);
    let rscale = 0.5 / (cr - 1.0);
    let m = [
        [cr, cg, cb],
        [bscale * cr, bscale * cg, 0.5],
        [0.5, rscale * cg, rscale * cb],
    ];
    let v = [rgb[0] as f64 / 255., rgb[1] as f64 / 255., rgb[2] as f64 / 255.];
    let mut out = [0i32; 3];
    for i in 0..3 {
        let mut d = m[i][0] * v[0] + m[i][1] * v[1] + m[i][2] * v[2];
        let chroma = i > 0;
        d *= (if chroma { 224. } else { 219. }) / 255.;
        d += (if chroma { 128. } else { 16. }) / 255.;
        out[i] = (d * 255. + 0.5) as u32 as i32;
    }
    (out[0], out[1], out[2])
}

/// Upload Y, U, V, A planes of a YUVA420P picture to CUDA device memory.
unsafe fn upload_yuva420p(cu: &Cuda, w: i32, h: i32,
                          data: [*const u8; 4], ls: [i32; 4],
                          x: i32, y: i32, until: Option<f64>) -> Static {
    let (cw, ch) = ((w + 1) / 2, (h + 1) / 2);
    // Room to the right of the A plane: the SIMD rows read one column past an odd width.
    let pitch = (w + 16) & !15;
    let cpitch = cw;
    let plane = |src: *const u8, stride: i32, pw: i32, ph: i32, dpitch: i32| -> Vec<u8> {
        let mut v = vec![0u8; (dpitch * ph) as usize];
        for r in 0..ph {
            std::ptr::copy_nonoverlapping(
                src.add((r * stride) as usize),
                v.as_mut_ptr().add((r * dpitch) as usize),
                pw as usize,
            );
        }
        v
    };
    let fy = plane(data[0], ls[0], w, h, pitch);
    let fu = plane(data[1], ls[1], cw, ch, cpitch);
    let fv = plane(data[2], ls[2], cw, ch, cpitch);
    let fa = plane(data[3], ls[3], w, h, pitch);
    let up = |v: &Vec<u8>| -> CuPtr {
        let p = cu.alloc(v.len());
        ck((cu.htod)(p, v.as_ptr() as *const c_void, v.len()), "upload");
        p
    };
    Static {
        y: up(&fy), a: up(&fa), u: up(&fu), v: up(&fv),
        pitch, cpitch, w, h,
        x: x & !1, y0: y & !1, until,
    }
}

/// Convert a PNG directly to YUVA420P in-process using libswscale (matching
/// ffmpeg's scale + format=rgba + colorchannelmixer=aa=.. + format=yuva420p).
unsafe fn load_static_png(cu: &Cuda, path: &str, scale_w: Option<i32>, opacity: Option<f32>,
                          x: i32, y: i32, until: Option<f64>, csp: ff::AVColorSpace) -> Static {
    let file = std::fs::File::open(path).unwrap_or_else(|e| fail(&format!("overlay {path}: {e}")));
    let mut dec = png::Decoder::new(file);
    dec.set_transformations(png::Transformations::normalize_to_color8());
    let mut rd = dec.read_info().unwrap_or_else(|e| fail(&format!("overlay png: {e}")));
    let mut buf = vec![0u8; rd.output_buffer_size()];
    let info = rd.next_frame(&mut buf).unwrap_or_else(|e| fail(&format!("overlay png: {e}")));
    let ch = info.color_type.samples();
    let (sw, sh) = (info.width as i32, info.height as i32);

    // Pack into RGBA8
    let mut rgba = vec![0u8; (sw * sh * 4) as usize];
    for i in 0..(sw * sh) as usize {
        let p = &buf[i * ch..];
        let (r, g, b, a) = match ch {
            1 => (p[0], p[0], p[0], 255),
            2 => (p[0], p[0], p[0], p[1]),
            3 => (p[0], p[1], p[2], 255),
            _ => (p[0], p[1], p[2], p[3]),
        };
        rgba[i * 4] = r;
        rgba[i * 4 + 1] = g;
        rgba[i * 4 + 2] = b;
        rgba[i * 4 + 3] = a;
    }

    // Optional resize (scale=W:-1 in RGBA, before colorchannelmixer, matching watermark_filter)
    let (dw, dh) = match scale_w {
        Some(tw) if tw > 0 && tw != sw => {
            let th = ((sh as i64 * tw as i64 + sw as i64 / 2) / sw as i64).max(1) as i32;
            (tw, th)
        }
        _ => (sw, sh),
    };

    let (src_rgba, src_w, src_h) = if (dw, dh) != (sw, sh) {
        let mut scaled = vec![0u8; (dw * dh * 4) as usize];
        let sws = ff::sws_getContext(
            sw, sh, ff::AVPixelFormat::AV_PIX_FMT_RGBA,
            dw, dh, ff::AVPixelFormat::AV_PIX_FMT_RGBA,
            ff::SWS_BICUBIC as c_int, null_mut(), null_mut(), null(),
        );
        if sws.is_null() {
            fail("sws_getContext rgba scale failed");
        }
        let s_data = [rgba.as_ptr(), null(), null(), null()];
        let s_ls = [sw * 4, 0, 0, 0];
        let d_data = [scaled.as_mut_ptr(), null_mut(), null_mut(), null_mut()];
        let d_ls = [dw * 4, 0, 0, 0];
        ff::sws_scale(sws, s_data.as_ptr(), s_ls.as_ptr(), 0, sh, d_data.as_ptr(), d_ls.as_ptr());
        ff::sws_freeContext(sws);
        (scaled, dw, dh)
    } else {
        (rgba, sw, sh)
    };

    // Optional opacity multiplier (colorchannelmixer=aa=opacity)
    let mut final_rgba = src_rgba;
    if let Some(op) = opacity {
        if (op - 1.0).abs() > 1e-6 {
            for px in final_rgba.chunks_exact_mut(4) {
                px[3] = ((px[3] as f32) * op).clamp(0.0, 255.0) as u8;
            }
        }
    }

    // Convert RGBA -> YUVA420P via libswscale with the clip's colour matrix
    let (cw, ch_h) = ((src_w + 1) / 2, (src_h + 1) / 2);
    let mut py = vec![0u8; (src_w * src_h) as usize];
    let mut pu = vec![0u8; (cw * ch_h) as usize];
    let mut pv = vec![0u8; (cw * ch_h) as usize];
    let mut pa = vec![0u8; (src_w * src_h) as usize];

    let sws = ff::sws_getContext(
        src_w, src_h, ff::AVPixelFormat::AV_PIX_FMT_RGBA,
        src_w, src_h, ff::AVPixelFormat::AV_PIX_FMT_YUVA420P,
        ff::SWS_BICUBIC as c_int, null_mut(), null_mut(), null(),
    );
    if sws.is_null() {
        fail("sws_getContext yuva420p failed");
    }
    let cs_id = match csp {
        ff::AVColorSpace::AVCOL_SPC_BT709 => ff::SWS_CS_ITU709,
        _ => ff::SWS_CS_ITU601,
    } as c_int;
    let coeffs = ff::sws_getCoefficients(cs_id);
    // srcRange = 1 (full-range RGB), dstRange = 0 (TV limited-range YUV)
    ff::sws_setColorspaceDetails(sws, coeffs, 1, coeffs, 0, 0, 1 << 16, 1 << 16);

    let s_data = [final_rgba.as_ptr(), null(), null(), null()];
    let s_ls = [src_w * 4, 0, 0, 0];
    let d_data = [py.as_mut_ptr(), pu.as_mut_ptr(), pv.as_mut_ptr(), pa.as_mut_ptr()];
    let d_ls = [src_w, cw, cw, src_w];
    ff::sws_scale(sws, s_data.as_ptr(), s_ls.as_ptr(), 0, src_h, d_data.as_ptr(), d_ls.as_ptr());
    ff::sws_freeContext(sws);

    upload_yuva420p(
        cu, src_w, src_h,
        [py.as_ptr(), pu.as_ptr(), pv.as_ptr(), pa.as_ptr()],
        [src_w, cw, cw, src_w],
        x, y, until,
    )
}

pub(crate) unsafe fn load_static(cu: &Cuda, s: &StaticSpec, csp: ff::AVColorSpace) -> Static {
    if let Some(img_path) = s.image.as_deref() {
        if s.planes.is_none() {
            return load_static_png(cu, img_path, s.scale_w, s.opacity, s.x, s.y, s.until, csp);
        }
    }
    let planes_path = s.planes.as_deref().unwrap_or_else(|| fail("static overlay needs planes or image"));
    let mut ictx: *mut ff::AVFormatContext = null_mut();
    av(ff::avformat_open_input(&mut ictx, cs(planes_path).as_ptr(), null(), null_mut()), "open overlay");
    av(ff::avformat_find_stream_info(ictx, null_mut()), "overlay info");
    let mut dec: *const ff::AVCodec = null();
    let idx = av(ff::av_find_best_stream(ictx, ff::AVMediaType::AVMEDIA_TYPE_VIDEO, -1, -1, &mut dec, 0), "overlay stream");
    let st = *(*ictx).streams.add(idx as usize);
    let dctx = ff::avcodec_alloc_context3(dec);
    av(ff::avcodec_parameters_to_context(dctx, (*st).codecpar), "overlay params");
    av(ff::avcodec_open2(dctx, dec, null_mut()), "overlay decoder");
    let pkt = ff::av_packet_alloc();
    let frame = ff::av_frame_alloc();
    let mut got = false;
    while !got && ff::av_read_frame(ictx, pkt) >= 0 {
        if (*pkt).stream_index == idx {
            av(ff::avcodec_send_packet(dctx, pkt), "overlay decode");
            got = ff::avcodec_receive_frame(dctx, frame) >= 0;
        }
        ff::av_packet_unref(pkt);
    }
    if !got {
        ff::avcodec_send_packet(dctx, null());
        got = ff::avcodec_receive_frame(dctx, frame) >= 0;
    }
    if !got {
        fail("overlay has no picture");
    }
    if (*frame).format != ff::AVPixelFormat::AV_PIX_FMT_YUVA420P as c_int {
        fail("overlay is not yuva420p");
    }
    upload_yuva420p(
        cu, (*frame).width, (*frame).height,
        [(*frame).data[0], (*frame).data[1], (*frame).data[2], (*frame).data[3]],
        [(*frame).linesize[0], (*frame).linesize[1], (*frame).linesize[2], (*frame).linesize[3]],
        s.x, s.y, s.until,
    )
}

pub(crate) unsafe fn overlay(cu: &Cuda, k: &BurnKernels, f: *mut ff::AVFrame, o: &Static, simd: i32) {
    let (mut dw, mut dh) = ((*f).width, (*f).height);
    let (mut d, mut dp) = ((*f).data[0] as CuPtr, (*f).linesize[0]);
    let (mut s, mut a, mut sp, mut sw, mut sh, mut x, mut y) = (o.y, o.a, o.pitch, o.w, o.h, o.x, o.y0);
    cu.run(k.ov_luma, o.w, o.h, &mut args!(d, dp, dw, dh, s, a, sp, sw, sh, x, y));
    let (mut duv, mut dpc) = ((*f).data[1] as CuPtr, (*f).linesize[1]);
    let (mut dwc, mut dhc) = ((dw + 1) / 2, (dh + 1) / 2);
    let (mut su, mut sv, mut cp, mut ap, mut simd) = (o.u, o.v, o.cpitch, o.pitch, simd);
    cu.run(k.ov_chroma, (o.w + 1) / 2, (o.h + 1) / 2,
           &mut args!(duv, dpc, dwc, dhc, su, sv, cp, a, ap, sw, sh, x, y, simd));
}

pub(crate) unsafe fn copy_frame(cu: &Cuda, src: *const ff::AVFrame, dst: *mut ff::AVFrame) {
    let (w, h) = ((*src).width as usize, (*src).height as usize);
    for (p, rows) in [(0usize, h), (1usize, h / 2)] {
        let c = crate::Memcpy2D::device(
            (*src).data[p] as CuPtr, (*src).linesize[p] as usize,
            (*dst).data[p] as CuPtr, (*dst).linesize[p] as usize, w, rows);
        ck((cu.memcpy2d)(&c, null_mut()), "copy");
    }
}

unsafe fn write_raw(cu: &Cuda, f: *const ff::AVFrame, out: &mut std::fs::File) {
    let (w, h) = ((*f).width as usize, (*f).height as usize);
    let mut y = vec![0u8; w * h];
    let mut uv = vec![0u8; w * h / 2];
    for (p, rows, buf) in [(0usize, h, &mut y), (1usize, h / 2, &mut uv)] {
        let c = crate::Memcpy2D::to_host((*f).data[p] as CuPtr, (*f).linesize[p] as usize,
                                         buf.as_mut_ptr(), w, w, rows);
        ck((cu.memcpy2d)(&c, null_mut()), "download");
    }
    ck((cu.sync)(), "sync");
    let (mut u, mut v) = (Vec::with_capacity(w * h / 4), Vec::with_capacity(w * h / 4));
    for pair in uv.chunks_exact(2) {
        u.push(pair[0]);
        v.push(pair[1]);
    }
    for b in [&y, &u, &v] {
        out.write_all(b).unwrap_or_else(|e| fail(&format!("raw output: {e}")));
    }
}

/// Apply hook -> ass -> mark stages to `cur` (starting from clean frame) and
/// dispatch each requested stage to its OutputSink.
#[allow(clippy::too_many_arguments)]
pub(crate) unsafe fn apply_stages(
    cu: &Cuda,
    bk: &BurnKernels,
    frames_ref: *mut ff::AVBufferRef,
    mut cur: *mut ff::AVFrame,
    t: f64,
    pts: i64,
    fw: i32,
    fh: i32,
    last: Stage,
    hook: Option<&Static>,
    ass: &mut Option<AssState>,
    mark: Option<&Static>,
    overlay_simd: i32,
    outs: &mut [OutputSink],
) {
    let fresh = || {
        let f = ff::av_frame_alloc();
        av(ff::av_hwframe_get_buffer(frames_ref, f, 0), "frame buffer");
        (*f).pts = pts;
        f
    };

    let mut sent = false;
    if outs.iter().any(|o| o.stage == Stage::Clean) {
        for o in outs.iter_mut().filter(|o| o.stage == Stage::Clean) {
            o.send_video(cu, cur);
        }
        sent = true;
    }

    if last >= Stage::Hook {
        if sent {
            let next = fresh();
            copy_frame(cu, cur, next);
            let mut old = cur;
            ff::av_frame_free(&mut old);
            cur = next;
            sent = false;
        }
        if let Some(h) = hook {
            if t >= 0.0 && h.until.map_or(true, |u| t <= u) {
                overlay(cu, bk, cur, h, overlay_simd);
            }
        }
        if outs.iter().any(|o| o.stage == Stage::Hook) {
            for o in outs.iter_mut().filter(|o| o.stage == Stage::Hook) {
                o.send_video(cu, cur);
            }
            sent = true;
        }
    }

    for stage in [Stage::Ass, Stage::Mark] {
        if stage > last {
            break;
        }
        if sent {
            let next = fresh();
            copy_frame(cu, cur, next);
            let mut old = cur;
            ff::av_frame_free(&mut old);
            cur = next;
            sent = false;
        }
        match stage {
            Stage::Ass => {
                if let Some(a) = ass.as_mut() {
                    let now_ms = (t * 1000.0) as i64;
                    a.update(cu, now_ms, fw, fh);
                    a.draw(cu, bk, cur);
                }
            }
            Stage::Mark => {
                if let Some(m) = mark {
                    overlay(cu, bk, cur, m, overlay_simd);
                }
            }
            Stage::Clean | Stage::Hook => {}
        }
        if outs.iter().any(|o| o.stage == stage) {
            for o in outs.iter_mut().filter(|o| o.stage == stage) {
                o.send_video(cu, cur);
            }
            sent = true;
        }
    }
    ff::av_frame_free(&mut cur);
}

unsafe fn run(spec: &Spec) -> usize {
    let mut hwdev: *mut ff::AVBufferRef = null_mut();
    let mut opts: *mut ff::AVDictionary = null_mut();
    ff::av_dict_set(&mut opts, cs("primary_ctx").as_ptr(), cs("1").as_ptr(), 0);
    av(ff::av_hwdevice_ctx_create(&mut hwdev, ff::AVHWDeviceType::AV_HWDEVICE_TYPE_CUDA, null(), opts, 0), "cuda device");
    ff::av_dict_free(&mut opts);
    let devctx = (*hwdev).data as *mut ff::AVHWDeviceContext;
    let cuda_ctx = *((*devctx).hwctx as *const *mut c_void);
    let cu = Cuda::load();
    ck((cu.ctx_push)(cuda_ctx), "context");
    let bk = BurnKernels::load(&cu);

    // Input: video on NVDEC, audio copied.
    let mut ictx: *mut ff::AVFormatContext = null_mut();
    av(ff::avformat_open_input(&mut ictx, cs(&spec.input).as_ptr(), null(), null_mut()), "open input");
    av(ff::avformat_find_stream_info(ictx, null_mut()), "stream info");
    let mut dec: *const ff::AVCodec = null();
    let vidx = av(ff::av_find_best_stream(ictx, ff::AVMediaType::AVMEDIA_TYPE_VIDEO, -1, -1, &mut dec, 0), "video stream");
    let aidx = ff::av_find_best_stream(ictx, ff::AVMediaType::AVMEDIA_TYPE_AUDIO, -1, vidx, null_mut(), 0);
    let st = *(*ictx).streams.add(vidx as usize);
    let ain = if aidx >= 0 { *(*ictx).streams.add(aidx as usize) } else { null_mut() };
    let tb = (*st).time_base;
    let tbf = tb.num as f64 / tb.den as f64;
    let par = (*st).codecpar;
    let (fw, fh) = ((*par).width, (*par).height);
    if fw <= 0 || fh <= 0 || fw % 2 != 0 || fh % 2 != 0 {
        fail("clip size must be positive and even");
    }
    let dctx = ff::avcodec_alloc_context3(dec);
    av(ff::avcodec_parameters_to_context(dctx, par), "decoder params");
    (*dctx).hw_device_ctx = ff::av_buffer_ref(hwdev);
    (*dctx).get_format = Some(pick_cuda);
    (*dctx).pkt_timebase = tb;
    (*dctx).thread_count = if spec.threads > 0 { spec.threads } else { 2 };
    av(ff::avcodec_open2(dctx, dec, null_mut()), "open decoder");
    let start = if (*ictx).start_time != ff::AV_NOPTS_VALUE { (*ictx).start_time } else { 0 };
    let usec = ff::AVRational { num: 1, den: 1_000_000 };
    let v_off = ff::av_rescale_q(start, usec, tb);
    let a_off = if ain.is_null() { 0 } else { ff::av_rescale_q(start, usec, (*ain).time_base) };

    let frames_ref = ff::av_hwframe_ctx_alloc(hwdev);
    let fc = (*frames_ref).data as *mut ff::AVHWFramesContext;
    (*fc).format = ff::AVPixelFormat::AV_PIX_FMT_CUDA;
    (*fc).sw_format = ff::AVPixelFormat::AV_PIX_FMT_NV12;
    (*fc).width = fw;
    (*fc).height = fh;
    (*fc).initial_pool_size = 40;
    av(ff::av_hwframe_ctx_init(frames_ref), "frame pool");

    let fr = ff::av_guess_frame_rate(ictx, st, null_mut());
    if fr.num <= 0 || fr.den <= 0 {
        fail("no frame rate");
    }
    let enc_tb = ff::AVRational { num: fr.den, den: fr.num };
    let coef = luma_coefficients((*par).color_space);
    if (*par).color_range == ff::AVColorRange::AVCOL_RANGE_JPEG {
        fail("full-range clip not supported by the GPU burn");
    }

    let mut outs: Vec<OutputSink> = Vec::new();
    for o in &spec.outputs {
        let stage = stage_of(&o.stage);
        let init = OutputInit {
            path: o.path.clone(),
            stage,
            raw: o.raw,
            fw, fh, enc_tb, fr,
            sar: (*par).sample_aspect_ratio,
            color_range: (*par).color_range,
            color_space: (*par).color_space,
            color_primaries: (*par).color_primaries,
            color_trc: (*par).color_trc,
            chroma_loc: (*par).chroma_location,
            encoder: spec.encoder.clone(),
            audio_par: if ain.is_null() { null() } else { (*ain).codecpar },
            audio_tb: if ain.is_null() { enc_tb } else { (*ain).time_base },
        };
        outs.push(OutputSink::open(init, frames_ref, cuda_ctx, cu.ctx_push));
    }
    let last = outs.iter().map(|o| o.stage).fold(Stage::Clean, |a, b| a.max(b));

    let hook = spec.hook.as_ref().map(|s| load_static(&cu, s, (*par).color_space));
    let mark = spec.mark.as_ref().map(|s| load_static(&cu, s, (*par).color_space));
    let mut ass = match &spec.ass {
        Some(a) if last >= Stage::Ass => Some(AssState::new(&cu, &a.file, &a.fonts_dir, fw, fh, coef)),
        _ => None,
    };

    let pkt = ff::av_packet_alloc();
    let frame = ff::av_frame_alloc();
    let mut written = 0usize;
    let mut last_pts = i64::MIN;

    let mut flushing = false;
    let mut done = false;
    let mut held = false;
    let mut drain_waits = 0u32;
    while !done {
        if !flushing {
            if !held && ff::av_read_frame(ictx, pkt) < 0 {
                flushing = true;
                ff::avcodec_send_packet(dctx, null());
            } else {
                held = false;
                if (*pkt).stream_index == vidx {
                    held = send_packet(dctx, pkt);
                } else if (*pkt).stream_index == aidx {
                    for o in outs.iter() {
                        o.send_audio_packet(pkt, a_off);
                    }
                }
                if !held {
                    ff::av_packet_unref(pkt);
                }
            }
        }
        loop {
            let r = ff::avcodec_receive_frame(dctx, frame);
            if r == ff::AVERROR_EOF {
                done = true;
                break;
            }
            if r < 0 {
                av(r, "decode");
                if flushing {
                    drain_waits += 1;
                    if drain_waits > DRAIN_WAITS {
                        fail("decoder did not finish draining");
                    }
                    if drain_waits > 10 {
                        std::thread::sleep(std::time::Duration::from_micros(100));
                    } else {
                        std::thread::yield_now();
                    }
                }
                break;
            }
            if (*frame).format != ff::AVPixelFormat::AV_PIX_FMT_CUDA as c_int {
                fail("decoder did not return CUDA frames");
            }
            let ffc = (*(*frame).hw_frames_ctx).data as *mut ff::AVHWFramesContext;
            if (*ffc).sw_format != ff::AVPixelFormat::AV_PIX_FMT_NV12 {
                fail("source is not 8-bit 4:2:0");
            }
            if (*frame).best_effort_timestamp == ff::AV_NOPTS_VALUE {
                fail("frame without a timestamp");
            }
            let ts = (*frame).best_effort_timestamp - v_off;
            let t = ts as f64 * tbf;
            let mut pts = ff::av_rescale_q(ts, tb, enc_tb);
            if pts <= last_pts {
                pts = last_pts + 1;
            }
            last_pts = pts;

            let cur = ff::av_frame_alloc();
            av(ff::av_hwframe_get_buffer(frames_ref, cur, 0), "frame buffer");
            (*cur).pts = pts;
            copy_frame(&cu, frame, cur);
            ff::av_frame_unref(frame);

            apply_stages(
                &cu, &bk, frames_ref, cur, t, pts, fw, fh, last,
                hook.as_ref(), &mut ass, mark.as_ref(), spec.overlay_simd, &mut outs,
            );
            written += 1;
        }
    }
    for o in outs {
        o.finish();
    }
    if written == 0 {
        fail("no frames burned");
    }
    written
}
