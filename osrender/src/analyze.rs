//! `osrender analyze <spec.json>` and `osrender analyze-batch <spec.json>`:
//! single-pass GPU analyzer(s) for clip windows.
//!
//! Uses CUDA pinned host memory (`cuMemHostAlloc`) + double-buffered async
//! writer thread so NVDEC and CUDA never stall waiting on disk/tmpfs writes,
//! and supports `small_rgb=true` so MediaPipe reads RGB24 directly with zero
//! CPU color conversion. `analyze-batch` opens the source MP4 and CUDA/PTX
//! context ONCE for all clips in a job.

use crate::{av, ck, cs, fail, pick_cuda, send_packet, Cuda, DRAIN_WAITS};
use ffmpeg_sys_next as ff;
use serde::{Deserialize, Serialize};
use std::ffi::{c_int, c_void};
use std::fs::File;
use std::io::{BufWriter, Write};
use std::ptr::{null, null_mut};
use std::sync::mpsc::sync_channel;

const TN2_W: i32 = 48;
const TN2_H: i32 = 27;
const BATCH: usize = 32;
const CU_MEMHOSTALLOC_PORTABLE: u32 = 1;

#[derive(Deserialize)]
struct AnalyzeSpec {
    input: String,
    #[serde(default)]
    ss: Option<f64>,
    #[serde(default)]
    to: Option<f64>,
    #[serde(default)]
    max_fps: Option<f64>,
    tn2_out: String,
    small_out: String,
    small_w: i32,
    small_h: i32,
    #[serde(default = "default_stride")]
    small_stride: usize,
    #[serde(default)]
    small_rgb: bool,
    meta_out: String,
    #[serde(default)]
    threads: i32,
}

#[derive(Deserialize)]
struct ClipWindow {
    ss: f64,
    to: f64,
    tn2_out: String,
    small_out: String,
    meta_out: String,
}

#[derive(Deserialize)]
struct BatchSpec {
    input: String,
    #[serde(default)]
    max_fps: Option<f64>,
    small_w: i32,
    small_h: i32,
    #[serde(default = "default_stride")]
    small_stride: usize,
    #[serde(default)]
    small_rgb: bool,
    #[serde(default)]
    threads: i32,
    clips: Vec<ClipWindow>,
}

fn default_stride() -> usize {
    4
}

#[derive(Serialize)]
struct AnalyzeMeta {
    orig_w: i32,
    orig_h: i32,
    src_fps: f64,
    fps: f64,
    keep_every: usize,
    frames: usize,
    small_w: i32,
    small_h: i32,
    small_rgb: bool,
    small_indices: Vec<usize>,
    pts_us: Vec<i64>,
    color_space: String,
    color_range: String,
}

pub fn main(spec_path: &str) -> usize {
    let spec: AnalyzeSpec = serde_json::from_str(
        &std::fs::read_to_string(spec_path).unwrap_or_else(|e| fail(&format!("analyze spec: {e}"))),
    )
    .unwrap_or_else(|e| fail(&format!("analyze spec: {e}")));
    let batch = BatchSpec {
        input: spec.input,
        max_fps: spec.max_fps,
        small_w: spec.small_w,
        small_h: spec.small_h,
        small_stride: spec.small_stride,
        small_rgb: spec.small_rgb,
        threads: spec.threads,
        clips: vec![ClipWindow {
            ss: spec.ss.unwrap_or(0.0).max(0.0),
            to: spec.to.unwrap_or(1e12),
            tn2_out: spec.tn2_out,
            small_out: spec.small_out,
            meta_out: spec.meta_out,
        }],
    };
    unsafe { run_batch(&batch) }
}

pub fn main_batch(spec_path: &str) -> usize {
    let batch: BatchSpec = serde_json::from_str(
        &std::fs::read_to_string(spec_path).unwrap_or_else(|e| fail(&format!("batch spec: {e}"))),
    )
    .unwrap_or_else(|e| fail(&format!("batch spec: {e}")));
    if batch.clips.is_empty() {
        fail("analyze-batch has no clips");
    }
    unsafe { run_batch(&batch) }
}

fn compute_keep_every(src_fps: f64, max_fps: Option<f64>) -> usize {
    let cap = max_fps.unwrap_or(0.0);
    if cap <= 0.0 || src_fps < cap * 1.5 {
        return 1;
    }
    let mut n = 2usize;
    while src_fps / (n as f64) > cap * 1.001 {
        n += 1;
    }
    n
}

fn color_space_name(csp: ff::AVColorSpace) -> &'static str {
    use ff::AVColorSpace::*;
    match csp {
        AVCOL_SPC_BT709 => "bt709",
        AVCOL_SPC_SMPTE170M => "smpte170m",
        AVCOL_SPC_BT470BG => "bt470bg",
        AVCOL_SPC_UNSPECIFIED => "unknown",
        _ => "other",
    }
}

fn color_range_name(rng: ff::AVColorRange) -> &'static str {
    use ff::AVColorRange::*;
    match rng {
        AVCOL_RANGE_MPEG => "tv",
        AVCOL_RANGE_JPEG => "pc",
        _ => "unknown",
    }
}

struct PinnedBuf {
    ptr: *mut u8,
    len: usize,
}
unsafe impl Send for PinnedBuf {}

impl PinnedBuf {
    unsafe fn alloc(cu: &Cuda, len: usize) -> PinnedBuf {
        let mut p: *mut c_void = null_mut();
        ck((cu.host_alloc)(&mut p, len.max(1), CU_MEMHOSTALLOC_PORTABLE), "host_alloc");
        PinnedBuf { ptr: p as *mut u8, len }
    }
    unsafe fn as_slice(&self, n: usize) -> &[u8] {
        std::slice::from_raw_parts(self.ptr, n.min(self.len))
    }
}

enum WriteChunk {
    Tn2(Vec<u8>),
    Small(Vec<u8>),
}

unsafe fn run_batch(batch: &BatchSpec) -> usize {
    let mut hwdev: *mut ff::AVBufferRef = null_mut();
    let mut opts: *mut ff::AVDictionary = null_mut();
    ff::av_dict_set(&mut opts, cs("primary_ctx").as_ptr(), cs("1").as_ptr(), 0);
    av(ff::av_hwdevice_ctx_create(&mut hwdev, ff::AVHWDeviceType::AV_HWDEVICE_TYPE_CUDA, null(), opts, 0), "cuda device");
    ff::av_dict_free(&mut opts);
    let devctx = (*hwdev).data as *mut ff::AVHWDeviceContext;
    let cuda_ctx = *((*devctx).hwctx as *const *mut c_void);

    let cu = Cuda::load();
    ck((cu.ctx_push)(cuda_ctx), "context");
    let ptx = cs(include_str!("kernels.ptx"));
    let mut module = null_mut();
    ck((cu.module_load)(&mut module, ptx.as_ptr() as *const c_void), "module");
    let mut k_downscale = null_mut();
    ck((cu.get_function)(&mut k_downscale, module, cs("nv12_to_rgb_small").as_ptr()), "nv12_to_rgb_small");

    let mut ictx: *mut ff::AVFormatContext = null_mut();
    av(ff::avformat_open_input(&mut ictx, cs(&batch.input).as_ptr(), null(), null_mut()), "open input");
    av(ff::avformat_find_stream_info(ictx, null_mut()), "stream info");
    let mut dec: *const ff::AVCodec = null();
    let vidx = av(ff::av_find_best_stream(ictx, ff::AVMediaType::AVMEDIA_TYPE_VIDEO, -1, -1, &mut dec, 0), "video stream");
    let st = *(*ictx).streams.add(vidx as usize);
    let par = (*st).codecpar;
    let (orig_w, orig_h) = ((*par).width, (*par).height);
    if orig_w <= 0 || orig_h <= 0 {
        fail("invalid source dimensions");
    }
    let tb = (*st).time_base;
    let tbf = tb.num as f64 / tb.den as f64;
    let fr = if (*st).avg_frame_rate.num > 0 && (*st).avg_frame_rate.den > 0 {
        (*st).avg_frame_rate
    } else {
        ff::av_guess_frame_rate(ictx, st, null_mut())
    };
    let src_fps = if fr.num > 0 && fr.den > 0 {
        fr.num as f64 / fr.den as f64
    } else {
        30.0
    };
    let keep_every = compute_keep_every(src_fps, batch.max_fps);
    let fps = src_fps / (keep_every as f64);
    let bt709: i32 = if (*par).color_space == ff::AVColorSpace::AVCOL_SPC_BT709 { 1 } else { 0 };
    let csp_name = color_space_name((*par).color_space).to_string();
    let rng_name = color_range_name((*par).color_range).to_string();

    let dctx = ff::avcodec_alloc_context3(dec);
    av(ff::avcodec_parameters_to_context(dctx, par), "decoder params");
    (*dctx).hw_device_ctx = ff::av_buffer_ref(hwdev);
    (*dctx).get_format = Some(pick_cuda);
    (*dctx).pkt_timebase = tb;
    (*dctx).thread_count = if batch.threads > 0 { batch.threads } else { 2 };
    av(ff::avcodec_open2(dctx, dec, null_mut()), "open decoder");

    let file_start_us = if (*ictx).start_time != ff::AV_NOPTS_VALUE { (*ictx).start_time } else { 0 };
    let usec = ff::AVRational { num: 1, den: 1_000_000 };
    let v_off = ff::av_rescale_q(file_start_us, usec, tb);

    let stride = batch.small_stride.max(1);
    let small_bgr_flag: i32 = if batch.small_rgb { 0 } else { 1 };
    let tn2_bytes = (TN2_W * TN2_H * 3) as usize;
    let small_bytes = (batch.small_w * batch.small_h * 3) as usize;
    let small_batch_cap = BATCH.div_ceil(stride) + 1;

    // Reusable GPU staging + CUDA pinned host staging across all clips in batch.
    let d_tn2 = cu.alloc(tn2_bytes * BATCH);
    let d_small = cu.alloc(small_bytes * small_batch_cap);
    let p_tn2 = PinnedBuf::alloc(&cu, tn2_bytes * BATCH);
    let p_small = PinnedBuf::alloc(&cu, small_bytes * small_batch_cap);

    let pkt = ff::av_packet_alloc();
    let frame = ff::av_frame_alloc();
    let eps = 0.5 / src_fps;
    let mut total_kept = 0usize;

    for clip in &batch.clips {
        let ss = clip.ss.max(0.0);
        let to = clip.to;

        let seek_us = file_start_us + (ss * 1_000_000.0) as i64;
        let _ = ff::av_seek_frame(ictx, -1, seek_us, ff::AVSEEK_FLAG_BACKWARD as c_int);
        ff::avcodec_flush_buffers(dctx);

        let tn2_path = clip.tn2_out.clone();
        let small_path = clip.small_out.clone();
        let (tx, rx) = sync_channel::<WriteChunk>(8);
        let writer = std::thread::spawn(move || {
            let mut tf = BufWriter::with_capacity(1 << 20, File::create(&tn2_path).unwrap_or_else(|e| fail(&format!("tn2_out: {e}"))));
            let mut sf = BufWriter::with_capacity(4 << 20, File::create(&small_path).unwrap_or_else(|e| fail(&format!("small_out: {e}"))));
            while let Ok(chunk) = rx.recv() {
                match chunk {
                    WriteChunk::Tn2(v) => tf.write_all(&v).unwrap_or_else(|e| fail(&format!("write tn2: {e}"))),
                    WriteChunk::Small(v) => sf.write_all(&v).unwrap_or_else(|e| fail(&format!("write small: {e}"))),
                }
            }
            tf.flush().unwrap_or_else(|e| fail(&format!("flush tn2: {e}")));
            sf.flush().unwrap_or_else(|e| fail(&format!("flush small: {e}")));
        });

        let mut small_indices: Vec<usize> = Vec::new();
        let mut pts_us: Vec<i64> = Vec::new();
        let mut in_window_idx = 0usize;
        let mut kept = 0usize;
        let mut tn2_queued = 0usize;
        let mut small_queued = 0usize;

        let flush_batches = |tn2_q: &mut usize, small_q: &mut usize| {
            if *tn2_q > 0 {
                let nbytes = *tn2_q * tn2_bytes;
                ck((cu.dtoh)(p_tn2.ptr as *mut c_void, d_tn2, nbytes), "dtoh tn2");
                tx.send(WriteChunk::Tn2(p_tn2.as_slice(nbytes).to_vec())).unwrap_or_else(|_| fail("writer died"));
                *tn2_q = 0;
            }
            if *small_q > 0 {
                let nbytes = *small_q * small_bytes;
                ck((cu.dtoh)(p_small.ptr as *mut c_void, d_small, nbytes), "dtoh small");
                tx.send(WriteChunk::Small(p_small.as_slice(nbytes).to_vec())).unwrap_or_else(|_| fail("writer died"));
                *small_q = 0;
            }
        };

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
                let raw_ts = (*frame).best_effort_timestamp;
                if raw_ts == ff::AV_NOPTS_VALUE {
                    ff::av_frame_unref(frame);
                    continue;
                }
                let t = (raw_ts - v_off) as f64 * tbf;
                if t < ss - eps {
                    ff::av_frame_unref(frame);
                    continue;
                }
                if t >= to - eps {
                    ff::av_frame_unref(frame);
                    done = true;
                    break;
                }

                let cur_in = in_window_idx;
                in_window_idx += 1;
                if cur_in % keep_every != 0 {
                    ff::av_frame_unref(frame);
                    continue;
                }

                let mut sy = (*frame).data[0] as u64;
                let mut suv = (*frame).data[1] as u64;
                let mut sp = (*frame).linesize[0];
                let mut sw = (*frame).width;
                let mut sh = (*frame).height;
                let mut bgr_flag: i32 = 0;
                let mut bt709_flag: i32 = bt709;

                let mut dw1 = TN2_W;
                let mut dh1 = TN2_H;
                let mut d1 = d_tn2 + (tn2_queued * tn2_bytes) as u64;
                cu.run(k_downscale, dw1, dh1, &mut args!(sy, suv, sp, sw, sh, d1, dw1, dh1, bgr_flag, bt709_flag));
                tn2_queued += 1;

                if kept % stride == 0 {
                    let mut dw2 = batch.small_w;
                    let mut dh2 = batch.small_h;
                    let mut d2 = d_small + (small_queued * small_bytes) as u64;
                    let mut bgr2: i32 = small_bgr_flag;
                    cu.run(k_downscale, dw2, dh2, &mut args!(sy, suv, sp, sw, sh, d2, dw2, dh2, bgr2, bt709_flag));
                    small_queued += 1;
                    small_indices.push(kept);
                }

                pts_us.push(((t - ss) * 1_000_000.0).round() as i64);
                kept += 1;
                ff::av_frame_unref(frame);

                if tn2_queued >= BATCH || small_queued >= small_batch_cap {
                    flush_batches(&mut tn2_queued, &mut small_queued);
                }
            }
        }
        if held {
            ff::av_packet_unref(pkt);
        }
        flush_batches(&mut tn2_queued, &mut small_queued);
        drop(tx);
        writer.join().unwrap_or_else(|_| fail("writer thread panicked"));

        if kept == 0 {
            fail("analyze decoded 0 frames");
        }
        let meta = AnalyzeMeta {
            orig_w, orig_h, src_fps, fps, keep_every, frames: kept,
            small_w: batch.small_w, small_h: batch.small_h, small_rgb: batch.small_rgb,
            small_indices, pts_us, color_space: csp_name.clone(), color_range: rng_name.clone(),
        };
        let meta_json = serde_json::to_string(&meta).unwrap_or_else(|e| fail(&format!("meta json: {e}")));
        std::fs::write(&clip.meta_out, meta_json).unwrap_or_else(|e| fail(&format!("write meta: {e}")));
        total_kept += kept;
    }

    let _ = (cu.host_free)(p_tn2.ptr as *mut c_void);
    let _ = (cu.host_free)(p_small.ptr as *mut c_void);
    total_kept
}
