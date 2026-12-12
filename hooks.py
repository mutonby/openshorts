import hashlib
import json
import math
import os
import tempfile
import re
import shutil
import subprocess
import urllib.request
import uuid
from PIL import Image, ImageColor, ImageDraw, ImageFont, ImageFilter

from ffmpeg_utils import video_encode_args, QUALITY, METADATA_SCRUB, finished_before_crash
import gpu_decode


def _truncate_bytes(text, max_bytes):
    """Trim to a byte budget without splitting a multi-byte character.

    Deliberately duplicated from main.truncate_bytes: this module stays free of
    main's heavy imports (cv2, mediapipe, torch) so it can be used standalone.
    """
    encoded = text.encode("utf-8")
    if len(encoded) <= max_bytes:
        return text
    return encoded[:max_bytes].decode("utf-8", "ignore")

FONT_URL = "https://github.com/googlefonts/noto-fonts/raw/main/hinted/ttf/NotoSerif/NotoSerif-Bold.ttf"
# The fonts ship in the repo's fonts/ folder, next to this module: never
# relative to the working directory (a worker or script started elsewhere
# would otherwise render every hook in PIL's bitmap font).
FONT_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), "fonts")
# SHA-256 of the NotoSerif-Bold.ttf that ships in fonts/. A download is used
# only if it is that exact file.
FONT_SHA256 = "3b2086a869bcded2aeb4416fc281ceec9d6ce3c06756cda19f8f763636204e7d"
FONT_DOWNLOAD_TIMEOUT = 30
FONT_MAX_BYTES = 8 * 1024 * 1024
FONT_PATH = os.path.join(FONT_DIR, "NotoSerif-Bold.ttf")
# Bundled (SIL OFL, see fonts/Montserrat-OFL.txt): the "pill" look's sans.
PILL_FONT_PATH = os.path.join(FONT_DIR, "Montserrat-ExtraBold.ttf")

# Typefaces the hook editor offers, all bundled so the server render and the
# browser preview use the same file. The size factor (share of the box width)
# evens out their visual weight: Anton is condensed, Montserrat wide.
HOOK_FONTS = {
    "montserrat": (PILL_FONT_PATH, 0.064),
    "anton": (os.path.join(FONT_DIR, "Anton-Regular.ttf"), 0.08),
    "serif": (FONT_PATH, 0.05),
}
HOOK_SIZE_SCALE = {"S": 0.8, "M": 1.0, "L": 1.3}

# Codepoint ranges NotoSerif has no glyphs for (would render as tofu boxes).
_EMOJI_RE = re.compile(
    "["
    "\U0001F000-\U0001FAFF"  # emoticons, symbols, transport, supplemental
    "\U00002600-\U000027BF"  # misc symbols + dingbats
    "\U0001F1E6-\U0001F1FF"  # regional indicators (flags)
    "\U00002B00-\U00002BFF"  # arrows, stars
    "\U0000FE0E\U0000FE0F"   # variation selectors
    "\U0000200D"             # zero-width joiner
    "\U000020E3"             # combining keycap
    "]+"
)

# Emoji-capable fonts, probed at runtime (Windows, WSL, Linux/Docker, macOS).
_EMOJI_FONT_CANDIDATES = [
    "C:\\Windows\\Fonts\\seguiemj.ttf",
    "/mnt/c/Windows/Fonts/seguiemj.ttf",
    "/usr/share/fonts/truetype/noto/NotoColorEmoji.ttf",
    "/usr/share/fonts/noto-emoji/NotoColorEmoji.ttf",
    "/System/Library/Fonts/Apple Color Emoji.ttc",
]


# Bitmap strike sizes color-emoji fonts ship with. NotoColorEmoji (the font
# the Docker image installs) ONLY loads at its strike size — asking for an
# arbitrary size raises "invalid pixel size" — so glyphs are rendered at the
# native size and rescaled at draw time.
_EMOJI_BITMAP_SIZES = [109, 128, 136, 160, 96, 72, 64, 32]


def _load_emoji_font(font_size):
    """Return (font, native_size) for an emoji-capable font, or None.

    native_size == font_size for scalable fonts (Segoe UI Emoji); for
    fixed-bitmap fonts (NotoColorEmoji) it is the strike size the font
    actually loaded at, and the renderer scales glyphs down from it."""
    for path in _EMOJI_FONT_CANDIDATES:
        if not os.path.exists(path):
            continue
        try:
            return ImageFont.truetype(path, font_size), font_size
        except Exception:
            pass
        for native in _EMOJI_BITMAP_SIZES:
            try:
                return ImageFont.truetype(path, native), native
            except Exception:
                continue
    return None


def _split_emoji_runs(text):
    """Split text into (is_emoji, chunk) runs."""
    runs = []
    pos = 0
    for m in _EMOJI_RE.finditer(text):
        if m.start() > pos:
            runs.append((False, text[pos:m.start()]))
        runs.append((True, m.group()))
        pos = m.end()
    if pos < len(text):
        runs.append((False, text[pos:]))
    return runs


def _emoji_scale(font, emoji_font):
    """Draw-time scale factor from the emoji font's native size to the text
    size. 1.0 for scalable emoji fonts; < 1 for fixed-bitmap strikes."""
    efont, native = emoji_font
    target = getattr(font, "size", native)
    return target / float(native) if native else 1.0


def _measure_width(draw, text, font, emoji_font):
    """Pixel width of a line, measuring emoji runs with the emoji font.

    emoji_font is the (font, native_size) pair from _load_emoji_font, or None."""
    width = 0.0
    for is_emoji, chunk in _split_emoji_runs(text):
        if is_emoji and emoji_font:
            width += (draw.textlength(chunk, font=emoji_font[0])
                      * _emoji_scale(font, emoji_font))
        else:
            width += draw.textlength(chunk, font=font)
    return width


def _render_emoji_chunk(chunk, emoji_font, scale, fill):
    """Rasterize an emoji run at the font's native size, scaled to the text
    size. Returns an RGBA image ready to alpha-composite, or None."""
    efont, native = emoji_font
    probe = ImageDraw.Draw(Image.new('RGBA', (1, 1)))
    w = int(probe.textlength(chunk, font=efont))
    if w <= 0:
        return None
    # Emoji glyphs can overshoot the em box slightly; 1.3x covers it.
    tmp = Image.new('RGBA', (w, int(native * 1.3)), (0, 0, 0, 0))
    d = ImageDraw.Draw(tmp)
    try:
        d.text((0, 0), chunk, font=efont, embedded_color=True)
    except TypeError:
        d.text((0, 0), chunk, font=efont, fill=fill)
    if scale == 1.0:
        return tmp
    return tmp.resize((max(int(w * scale), 1), max(int(tmp.height * scale), 1)),
                      Image.LANCZOS)


def _draw_mixed(img, draw, xy, text, font, emoji_font, fill, outline=None):
    """Draw a line onto img, rendering emoji runs with the emoji font (in
    color if supported, rescaled when the font is a fixed-size bitmap).
    outline: optional (color, px) stroke drawn under the text."""
    x, y = xy
    stroke_w = outline[1] if outline else 0
    stroke_fill = outline[0] if outline else None
    for is_emoji, chunk in _split_emoji_runs(text):
        if is_emoji and emoji_font:
            scale = _emoji_scale(font, emoji_font)
            rendered = _render_emoji_chunk(chunk, emoji_font, scale, fill)
            if rendered is not None:
                img.alpha_composite(rendered, (int(x), int(y)))
                x += draw.textlength(chunk, font=emoji_font[0]) * scale
        else:
            if stroke_w:
                draw.text((x, y), chunk, font=font, fill=fill,
                          stroke_width=stroke_w, stroke_fill=stroke_fill)
            else:
                draw.text((x, y), chunk, font=font, fill=fill)
            x += draw.textlength(chunk, font=font)


def _break_long_word(draw, word, font, emoji_font, max_width):
    """Character-level hard wrap for a single word wider than max_width."""
    pieces = []
    current = ""
    for ch in word:
        if current and _measure_width(draw, current + ch, font, emoji_font) > max_width:
            pieces.append(current)
            current = ch
        else:
            current += ch
    if current:
        pieces.append(current)
    return pieces

def download_font_if_needed():
    """Fetches the serif hook font only when the bundled copy is missing
    (fonts/ ships it): with a timeout, and kept only if its SHA-256 matches
    the bundled file's. Anything else is logged and the hook falls back to
    PIL's default font (logged again where the font is loaded)."""
    if os.path.exists(FONT_PATH):
        return
    print(f"⚠️ Bundled hook font missing at {FONT_PATH}; downloading it from {FONT_URL}")
    temp = None
    try:
        os.makedirs(FONT_DIR, exist_ok=True)
        req = urllib.request.Request(FONT_URL, headers={'User-Agent': 'Mozilla/5.0'})
        with urllib.request.urlopen(req, timeout=FONT_DOWNLOAD_TIMEOUT) as response:
            data = response.read(FONT_MAX_BYTES + 1)
        if len(data) > FONT_MAX_BYTES:
            raise ValueError(f"download larger than {FONT_MAX_BYTES} bytes")
        digest = hashlib.sha256(data).hexdigest()
        if digest != FONT_SHA256:
            raise ValueError(f"SHA-256 {digest} does not match the bundled font's {FONT_SHA256}")
        temp = f"{FONT_PATH}.{uuid.uuid4().hex}.part"
        with open(temp, 'wb') as out_file:
            out_file.write(data)
        os.replace(temp, FONT_PATH)
        temp = None
        print("✅ Font downloaded and verified.")
    except Exception as e:
        print(f"❌ Failed to download the hook font: {type(e).__name__}: {e}")
    finally:
        if temp and os.path.exists(temp):
            try:
                os.remove(temp)
            except OSError as e:
                print(f"⚠️ Could not remove partial font download {temp}: {e}")

# Hook visual styles. Each maps to box fill (RGBA, alpha 0 = no box), text
# color, and an optional text outline (color, px) for box-less looks.
HOOK_STYLES = {
    # Default. TikTok-native look: every line its own white rounded box,
    # black bold sans (Montserrat ExtraBold).
    "pill":    {"box": (255, 255, 255, 250), "text": (0, 0, 0), "outline": None, "shadow": False,
                "font": PILL_FONT_PATH, "pills": True},
    # White card, black serif text (original look).
    "classic": {"box": (255, 255, 255, 240), "text": (0, 0, 0), "outline": None, "shadow": True},
    # Dark card, white text.
    "dark":    {"box": (18, 18, 20, 235),    "text": (255, 255, 255), "outline": None, "shadow": True},
    # Bright yellow card, black text (high-contrast TikTok look).
    "yellow":  {"box": (255, 214, 0, 245),   "text": (0, 0, 0), "outline": None, "shadow": True},
    # Red "breaking" card, white text.
    "red":     {"box": (220, 38, 38, 245),   "text": (255, 255, 255), "outline": None, "shadow": True},
    # No box: white text with a thick black outline (caption/MrBeast style).
    "outline": {"box": (0, 0, 0, 0),         "text": (255, 255, 255), "outline": ((0, 0, 0), 8), "shadow": False},
    # No box: yellow text with black outline.
    "outline_yellow": {"box": (0, 0, 0, 0),  "text": (255, 214, 0),   "outline": ((0, 0, 0), 8), "shadow": False},
}


def _draw_pills(lines, font, emoji_font, font_size, box_fill, text_fill, output_image_path,
                *, outline=None, corner_radius=None):
    """One rounded box per line, stacked and centred (the "pill" style).

    Every box has the same height (from the font's own ascent/descent plus
    accents), so the stack reads as one block whatever the letters are.
    """
    lines = [ln for ln in lines if ln.strip()] or [" "]
    outline_padding = outline[1] + 2 if outline else 0
    pad_x = max(int(font_size * 0.48), outline_padding)
    pad_y = max(int(font_size * 0.24), outline_padding)
    radius = int(font_size * 0.36) if corner_radius is None else corner_radius
    probe = ImageDraw.Draw(Image.new('RGBA', (1, 1)))
    top, bottom = probe.textbbox((0, 0), "ÁÉÍÓÚÑgjpqy", font=font)[1::2]
    line_h = (bottom - top) + 2 * pad_y
    widths = [int(_measure_width(probe, ln, font, emoji_font)) for ln in lines]
    canvas_w = max(widths) + 2 * pad_x + 40
    canvas_h = line_h * len(lines) + 40

    img = Image.new('RGBA', (canvas_w, canvas_h), (0, 0, 0, 0))
    draw = ImageDraw.Draw(img)
    for i, (ln, w) in enumerate(zip(lines, widths)):
        box_w = w + 2 * pad_x
        x0 = (canvas_w - box_w) // 2
        y0 = 20 + i * line_h
        draw.rounded_rectangle([x0, y0, x0 + box_w, y0 + line_h], radius=radius, fill=box_fill)
        _draw_mixed(img, draw, (x0 + pad_x, y0 + pad_y - top), ln, font, emoji_font,
                    fill=text_fill, outline=outline)
    img.save(output_image_path, format="PNG")
    return output_image_path, canvas_w, canvas_h


def create_hook_image(text, target_width, output_image_path="hook_overlay.png", font_scale=1.0, style="pill",
                      font=None, design=None):
    """
    Generates a hook overlay image using pixel-based wrapping.
    target_width: The max width the box should occupy (e.g. 85% of video)
    style: a built-in hook style. Optional design fields override its artwork.
    """
    download_font_if_needed()

    look = HOOK_STYLES.get(style, HOOK_STYLES["pill"])
    box_fill = look["box"]
    text_fill = look["text"]
    outline = look["outline"]
    draw_shadow = look["shadow"]
    
    # Configuration
    padding_x = 30 # Balanced padding
    padding_y = 25 
    line_spacing = 20 # Increased spacing
    cornerradius = 20
    shadow_offset = (5, 5) 
    
    # Font Size Calculation (approx 5% of width - tuned to match Noto Serif Bold metrics in browser)
    pills = bool(look.get("pills"))
    if design:
        pixels_per_unit = target_width / (1080 * 0.9) * font_scale
        pills = design["shape"] == "pill"
        alpha = 0 if design["shape"] == "none" else 255
        box_fill = (*ImageColor.getrgb(design["background_color"]), alpha)
        text_fill = ImageColor.getrgb(design["text_color"])
        stroke = round(design["outline_width"] * pixels_per_unit)
        outline = (ImageColor.getrgb(design["outline_color"]), stroke) if stroke else None
        cornerradius = round(design["corner_radius"] * pixels_per_unit)
        draw_shadow = False
        if design["text_case"] == "uppercase":
            text = text.upper()
    has_box = box_fill[3] > 0
    # A chosen typeface (HOOK_FONTS key) wins; otherwise the style's own
    # (pill -> Montserrat, the rest -> Noto Serif, as they always rendered).
    default_font = "montserrat" if pills else "serif"
    font_path, size_factor = HOOK_FONTS.get(font or default_font, HOOK_FONTS[default_font])
    base_font_size = int(target_width * size_factor)
    font_size = int(base_font_size * font_scale)
    if design:
        outline_padding = outline[1] + 2 if outline else 0
        padding_x = max(int(font_size * 0.48) if pills else padding_x, outline_padding)
        padding_y = max(padding_y, outline_padding)
    
    try:
        font = ImageFont.truetype(font_path, font_size)
    except Exception as e:
        print(f"⚠️ Warning: Could not load hook font {font_path}; falling back to PIL's default "
              f"bitmap font, so this hook will not look as designed. Error: {type(e).__name__}: {e}")
        font = ImageFont.load_default()

    # Emoji handling: render with an emoji-capable font if one exists,
    # otherwise strip emoji instead of drawing tofu boxes.
    emoji_font = None
    if _EMOJI_RE.search(text):
        emoji_font = _load_emoji_font(font_size)
        if emoji_font is None:
            text = _EMOJI_RE.sub("", text)
            text = re.sub(r"[ \t]{2,}", " ", text).strip()

    # Wrap text logic (Pixel-based)
    dummy_img = Image.new('RGBA', (1, 1))
    draw = ImageDraw.Draw(dummy_img)

    max_text_width = target_width - (2 * padding_x)
    if design:
        max_text_width = max(1, max_text_width - 40)

    # Handle manual newlines first
    paragraphs = text.split('\n')
    lines = []

    for p in paragraphs:
        if not p.strip():
            lines.append("")
            continue

        words = p.split()
        current_line = []

        for word in words:
            # Test if adding word fits
            test_line = ' '.join(current_line + [word])
            w = _measure_width(draw, test_line, font, emoji_font)

            if w <= max_text_width:
                current_line.append(word)
                continue

            # Word doesn't fit on the current line
            if current_line:
                lines.append(' '.join(current_line))
                current_line = []

            if _measure_width(draw, word, font, emoji_font) <= max_text_width:
                current_line = [word]
            else:
                # Single word wider than the box: hard-wrap it character-wise
                # so it can't get cut off at the edges.
                pieces = _break_long_word(draw, word, font, emoji_font, max_text_width)
                lines.extend(pieces[:-1])
                current_line = [pieces[-1]] if pieces else []

        if current_line:
            lines.append(' '.join(current_line))

    if pills:
        return _draw_pills(lines, font, emoji_font, font_size, box_fill, text_fill,
                           output_image_path, outline=outline,
                           corner_radius=cornerradius if design else None)

    # Recalculate true width/height
    max_line_width = 0
    text_heights = []

    for line in lines:
        if not line:
            text_heights.append(font_size) # Use font size for empty line height
            continue

        w = _measure_width(draw, line, font, emoji_font)
        bbox = draw.textbbox((0, 0), line, font=font)
        h = bbox[3] - bbox[1]
        max_line_width = max(max_line_width, int(w))
        text_heights.append(h)
    
    # Box dimensions
    # We want the box to fit the text exactly + padding
    # Ensure min width for aesthetic reasons if text is short (at least 30% of target)
    box_width = max(max_line_width + (2 * padding_x), int(target_width * 0.3))
    
    # Total Text Height: sum(heights) + spacing * (n-1)
    if not text_heights:
         total_text_height = font_size
    else:
         total_text_height = sum(text_heights) + (len(text_heights) - 1) * line_spacing
         
    box_height = total_text_height + (2 * padding_y)
    
    # Create Final Image with Rounded Corners and Shadow
    # 1. Canvas for Shadow (larger than box)
    canvas_w = box_width + 40
    canvas_h = box_height + 40
    
    img = Image.new('RGBA', (canvas_w, canvas_h), (0, 0, 0, 0))
    draw = ImageDraw.Draw(img)

    # 2. Draw Shadow (only for boxed styles)
    if draw_shadow and has_box:
        shadow_box = [
            (20 + shadow_offset[0], 20 + shadow_offset[1]),
            (20 + box_width + shadow_offset[0], 20 + box_height + shadow_offset[1])
        ]
        draw.rounded_rectangle(shadow_box, radius=cornerradius, fill=(0, 0, 0, 100))
        # 3. Blur Shadow
        img = img.filter(ImageFilter.GaussianBlur(5))

    # 4. Draw Box (sharper, on top of blurred shadow)
    draw_final = ImageDraw.Draw(img)

    if has_box:
        main_box = [
            (20, 20),
            (20 + box_width, 20 + box_height)
        ]
        draw_final.rounded_rectangle(main_box, radius=cornerradius, fill=box_fill)

    # 5. Draw Text
    current_y = 20 + padding_y - 2 # Minor visual adjustment
    for i, line in enumerate(lines):
        if not line:
            current_y += font_size + line_spacing
            continue

        line_w = _measure_width(draw_final, line, font, emoji_font)
        bbox = draw_final.textbbox((0, 0), line, font=font)
        line_h = text_heights[i] if i < len(text_heights) else bbox[3] - bbox[1]

        # Center X
        x = 20 + int(box_width - line_w) // 2

        # Draw text in the style's color (emoji runs use the emoji font)
        _draw_mixed(img, draw_final, (x, current_y), line, font, emoji_font,
                    fill=text_fill, outline=outline)

        current_y += line_h + line_spacing
        
    img.save(output_image_path, format="PNG")
    return output_image_path, canvas_w, canvas_h

def _auto_place(video_path, text, target_box_width, hook_filename, font_scale, style, font,
                video_width, video_height, duration, ranges, has_captions, first_dims,
                face_aware=True, start=0.0, design=None, precomputed_faces=None):
    """position='auto': pick the height (and, only if every height covers a
    face, a smaller text) with hook_placement. Returns {"image": (path, w, h),
    "y_px", "y", "scale"}, or None to fall back to the legacy top spot (no
    readable frames, no MediaPipe, or nothing fits between the bands)."""
    import hook_placement
    import layout_ranges as _layouts

    window_end = start + (float(duration) if duration else hook_placement.DEFAULT_WINDOW)
    if ranges is None and video_path:
        ranges = _layouts.read(video_path)
    ranges = _layouts.normalise(ranges)
    bands = hook_placement.caption_bands(ranges, start, window_end, has_captions)
    # A WIDE picture floats in blur: keep the hook in the blur when it fits,
    # and only fall back to the caption-only rule when it does not.
    pictures = hook_placement.content_bands(ranges, start, window_end)
    # Faces: the caller's (the fused GPU render already projected them, so
    # the clip is not decoded again), none when face_aware is off (a plan
    # made before the clip exists), else read from the video. None (nothing
    # readable) keeps the top spot below.
    if precomputed_faces is not None:
        frames = precomputed_faces
    elif not face_aware:
        frames = []
    else:
        frames = hook_placement.detect_faces(video_path, start, window_end)
    if frames is None:
        print("   ℹ️ Hook placement: no frames read, keeping the top spot.")
        return None

    dims = {1.0: first_dims}

    def measure(rel):
        if rel not in dims:
            _, w, h = create_hook_image(text, target_box_width, hook_filename,
                                        font_scale=font_scale * rel, style=style, font=font,
                                        design=design)
            dims[rel] = (w, h)
        w, h = dims[rel]
        return w / video_width, h / video_height

    y = None
    if pictures:
        rel, y, cost = hook_placement.best_scale(measure, frames,
                                                 sorted(set(bands) | set(pictures)))
        if y is not None:
            bands = sorted(set(bands) | set(pictures))
    if y is None:
        rel, y, cost = hook_placement.best_scale(measure, frames, bands)
    if y is None:
        print("   ℹ️ Hook placement: no spot clears the captions, keeping the top spot.")
        return None
    # The temp PNG holds the last size measured: render the chosen one again.
    _, w, h = create_hook_image(text, target_box_width, hook_filename,
                                font_scale=font_scale * rel, style=style, font=font,
                                design=design)
    n_faces = sum(len(f) for f in frames)
    print(f"   🎯 Hook placement: y={y:.2f} scale={rel:g} face cover={cost:.2f} "
          f"({n_faces} faces in {len(frames)} frames, bands={bands})")
    return {"image": (hook_filename, w, h), "y_px": int(round(y * video_height)),
            "y": round(y, 3), "scale": rel}


def seam_hook_y(ranges, video_height, box_h):
    """Top of the hook on a streamer stack. The seam (composition.py records
    it in the layout ranges) is over neither the face nor the action; when the
    captions sit on it too, the hook goes just under them, over the top of the
    game for its few seconds, never over the streamer's face."""
    import layout_ranges as _layouts
    seam = _layouts.seam_of(ranges or [], 0.0)
    if seam is None:
        seam = _layouts.STACK_SEAM_DEFAULT
    caption_y = None
    for r in _layouts.normalise(ranges or []):
        if r["layout"] == "stack" and r["start"] <= 0.0 + 1e-6:
            caption_y = r.get("caption_y", seam)
    seam_px = int(video_height * seam)
    if caption_y is not None and abs(caption_y - seam) < 0.02:
        return min(int(video_height * 0.80) - box_h, seam_px + int(video_height * 0.045))
    return max(int(video_height * 0.06), seam_px - box_h // 2)


def _positioned_image(video_path, text, image_path, width, height, *, position,
                      font_scale, style, font, duration, layout_ranges,
                      has_captions, face_aware, start=0.0, design=None,
                      precomputed_faces=None):
    target_width = int(width * 0.9)
    _, box_w, box_h = create_hook_image(text, target_width, image_path,
                                        font_scale=font_scale, style=style, font=font,
                                        design=design)
    placed = None
    if position == "auto":
        placed = _auto_place(video_path, text, target_width, image_path, font_scale,
                             style, font, width, height, duration, layout_ranges,
                             has_captions, (box_w, box_h), face_aware, start=start,
                             design=design, precomputed_faces=precomputed_faces)
        if placed:
            _, box_w, box_h = placed["image"]
    if placed:
        y = placed["y_px"]
    elif position == "center":
        y = (height - box_h) // 2
    elif position == "seam":
        y = seam_hook_y(layout_ranges, height, box_h)
    else:
        y = int(height * (0.70 if position == "bottom" else 0.20))
    return (width - box_w) // 2, y, box_h, placed


def plan_overlay(text, width, height, *, position="auto", font_scale=1.0, style="pill", font=None,
                 duration=None, layout_ranges=None, has_captions=True, design=None):
    """The hook image and where it goes on a ``width`` x ``height`` clip that
    is not rendered yet: (image path, x, y, placement or None). The same
    drawing and the same placement add_hook_to_video makes with
    ``face_aware=False``, which reads nothing from the video (the layout
    ranges say where the captions and the picture are). The caller deletes
    the image."""
    if layout_ranges is None:
        raise ValueError("planning a hook without a video needs its layout ranges")
    image = os.path.join(tempfile.gettempdir(), f"temp_hook_{uuid.uuid4().hex[:8]}_plan.png")
    x, y, _box_h, placed = _positioned_image(
        None, text, image, width, height, position=position, font_scale=font_scale, style=style,
        font=font, duration=duration, layout_ranges=layout_ranges, has_captions=has_captions,
        face_aware=False, design=design)
    return image, x, y, placed


def add_hook_and_cta_to_video(video_path, text, output_path, *, cta, position="auto",
                              font_scale=1.0, duration=None, style="pill", font=None,
                              layout_ranges=None, has_captions=True, face_aware=True,
                              design=None):
    """Burn a closing call to action and an optional opening hook in one encode."""
    info = json.loads(subprocess.check_output([
        "ffprobe", "-v", "error", "-select_streams", "v:0", "-show_entries",
        "stream=width,height,duration:format=duration", "-of", "json", video_path,
    ], timeout=30))
    stream = info["streams"][0]
    width, height = int(stream["width"]), int(stream["height"])
    stream_duration = stream.get("duration")
    if stream_duration in (None, "N/A") or float(stream_duration) <= 0:
        stream_duration = info["format"]["duration"]
    clip_duration = float(stream_duration)
    cta_duration = float(cta["duration_seconds"])
    if not (math.isfinite(clip_duration) and clip_duration > 0 and
            math.isfinite(cta_duration) and cta_duration > 0):
        raise ValueError("Invalid video or call-to-action duration")
    cta_start = max(0.0, clip_duration - cta_duration)
    hook_end = min(float(duration), cta_start) if duration is not None else cta_start

    with tempfile.TemporaryDirectory(prefix="openshorts-text-") as temp_dir:
        shared = dict(style=style, font=font, layout_ranges=layout_ranges,
                      has_captions=has_captions, face_aware=face_aware, design=design)
        cta_image = os.path.join(temp_dir, "cta.png")
        x, y, _, _ = _positioned_image(
            video_path, cta["text"], cta_image, width, height,
            position=cta["position"], font_scale=HOOK_SIZE_SCALE[cta["size"]],
            start=cta_start, duration=clip_duration - cta_start, **shared)
        inputs = []
        graph = "[0:v]"
        if text and hook_end > 0:
            hook_image = os.path.join(temp_dir, "hook.png")
            hook_x, hook_y, _, _ = _positioned_image(
                video_path, text, hook_image, width, height, position=position,
                font_scale=font_scale, duration=hook_end, **shared)
            inputs.extend(["-i", hook_image])
            graph += f"[1:v]overlay={hook_x}:{hook_y}:enable='lt(t,{hook_end:.6f})'[intro];[intro]"

        cta_input = 2 if inputs else 1
        inputs.extend(["-i", cta_image])
        graph += f"[{cta_input}:v]overlay={x}:{y}:enable='gte(t,{cta_start:.6f})'[text]"
        cmd = ["ffmpeg", "-y", "-i", video_path, *inputs, "-filter_complex", graph,
               "-map", "[text]", "-map", "0:a?", *_encode_tail(), output_path]
        result = _run_encode(cmd, video_path, [output_path])
        if result.returncode != 0 and not finished_before_crash(result, [output_path]):
            raise subprocess.CalledProcessError(result.returncode, cmd, result.stdout, result.stderr)


def plan_hook_overlay(text, video_width, video_height, stem="clip", position="auto",
                      font_scale=1.0, duration=5.0, style="pill", font=None,
                      layout_ranges=None, has_captions=True, precomputed_faces=None,
                      design=None):
    """Build the hook PNG and compute where it goes without touching an
    encoded clip, for the fused GPU render+burn path: placement uses the
    face boxes it already projected (``precomputed_faces``) instead of
    decoding the reframed clip again. Same drawing and placement as
    plan_overlay / add_hook_to_video (one code path: _positioned_image).
    Returns {"img_path", "x", "y", "y_frac", "scale", "height"}; the caller
    removes ``img_path``."""
    image = os.path.join(
        tempfile.gettempdir(),
        f"temp_hook_{uuid.uuid4().hex[:8]}_{_truncate_bytes(stem, 80)}.png")
    x, y, box_h, placed = _positioned_image(
        None, text, image, video_width, video_height, position=position,
        font_scale=font_scale, style=style, font=font, duration=duration,
        layout_ranges=layout_ranges, has_captions=has_captions, face_aware=True,
        design=design, precomputed_faces=precomputed_faces)
    print(f"🎬 Overlaying hook: '{text}' at {x},{y}")
    return {
        "img_path": image,
        "x": x,
        "y": y,
        "y_frac": placed["y"] if placed else None,
        "scale": placed["scale"] if placed else 1.0,
        "height": round(box_h / video_height, 3),
    }


def add_hook_to_video(video_path, text, output_path, position="top", font_scale=1.0, duration=None, style="pill",
                      also=None, font=None, layout_ranges=None, has_captions=True,
                      mark=None, face_aware=True, design=None, clean=True):
    """
    Overlays text hook onto video.
    position: 'top', 'center', 'bottom', 'seam' (the streamer stack's
    facecam/gameplay seam), or 'auto' (hook_placement: off the
      faces in the hook's window and off the caption bands; what the job
      pipeline and an editor left on "auto" use). An explicit top/center/
      bottom is drawn exactly where it always was.
    layout_ranges / has_captions: only read by 'auto', to know where the
      captions sit (seam on SPLIT stretches, bottom elsewhere). None reads
      the clip's own ``.layout.json`` sidecar.
    font_scale: float multiplier (1.0 = default)
    style: hook look (see HOOK_STYLES)
    also: optional (vf, path): ALSO write ``path`` = the hooked picture with
      ``vf`` applied (the captions), from the same decode. The editor
      re-captions from the hooked-only picture, but most clips are never
      re-captioned, so with ``also`` that file is not encoded: a recipe
      (overlay image + position) is kept instead and ``materialize`` encodes
      it the first time it is asked for (``HOOK_LAZY=0``: encode it here).
    mark: optional (logo_path, make_filter, path), only with ``also``: ALSO
      write ``path`` = the captioned picture with the free-plan mark, from the
      same decode (the served ``wm_`` copy, see main.mark_delivery).
      ``make_filter(vw, vh, video=, logo=, out=)`` is main.watermark_filter.
    clean: with ``mark``, False writes only the marked copy and keeps a
      recipe for the clean captioned file instead (clean_twin.py, ``also[2]``
      = the caption file it is made from).
    """
    if not os.path.exists(video_path):
        raise FileNotFoundError(f"Video {video_path} not found")

    # 1. Probe video width to scale text properly
    try:
        cmd = ['ffprobe', '-v', 'error', '-show_entries', 'stream=width,height', '-of', 'csv=s=x:p=0', video_path]
        res = subprocess.check_output(cmd, timeout=60).decode().strip()
        # Takes first stream if multiple
        dims = res.split('\n')[0].split('x')
        video_width = int(dims[0])
        video_height = int(dims[1])
    except Exception as e:
        print(f"⚠️ FFprobe failed: {e}. Assuming 1080x1920")
        video_width = 1080
        video_height = 1920
        
    # Unique per invocation so parallel jobs can't overwrite each other's overlay.
    # The uuid alone guarantees that; the source name rides along only as a
    # debugging hint, so it is trimmed by BYTES (filesystems cap at 255 bytes,
    # and one Bengali or Arabic character costs three). Embedding it untrimmed
    # raised OSError 36 and killed the endpoint in prod on 26-jul-2026.
    # In the system temp dir, not the working directory: the process may run
    # from a read-only tree (the remote worker's container), where writing the
    # overlay next to the code failed and every clip came out without its hook.
    stem = os.path.splitext(os.path.basename(video_path))[0]
    hook_filename = os.path.join(
        tempfile.gettempdir(),
        f"temp_hook_{uuid.uuid4().hex[:8]}_{_truncate_bytes(stem, 80)}.png")
    
    try:
        img_path = hook_filename
        overlay_x, overlay_y, box_h, placed = _positioned_image(
            video_path, text, img_path, video_width, video_height, position=position,
            font_scale=font_scale, style=style, font=font, duration=duration,
            layout_ranges=layout_ranges, has_captions=has_captions, face_aware=face_aware,
            design=design)

        print(f"🎬 Overlaying hook: '{text}' at {overlay_x},{overlay_y}")
        
        overlay = _overlay_graph(overlay_x, overlay_y, duration)
        tail = _encode_tail()
        lazy = also is not None and LAZY
        hooked_out = [] if lazy else ['-map', '[h]', '-map', '0:a?', *tail, output_path]
        clean = clean or not (also and mark)
        if also and mark:
            extra_vf, extra_path = also[:2]
            logo_path, make_filter, mark_path = mark
            marked = make_filter(video_width, video_height, video="[sm]",
                                 logo="[2:v]", out="[m]")
            captioned = f"{extra_vf},split=2[s][sm]" if clean else f"{extra_vf}[sm]"
            graph = (f"{overlay},{captioned};{marked}" if lazy else
                     f"{overlay},split=2[h][c];[c]{captioned};{marked}")
            clean_out = ['-map', '[s]', '-map', '0:a?', *tail, extra_path] if clean else []
            ffmpeg_cmd = [
                'ffmpeg', '-y',
                '-i', video_path,
                '-i', img_path,
                '-i', logo_path,
                '-filter_complex', graph,
                *hooked_out,
                *clean_out,
                '-map', '[m]', '-map', '0:a?', *tail, mark_path,
            ]
        elif also:
            extra_vf, extra_path = also[:2]
            graph = (f"{overlay},{extra_vf}[s]" if lazy else
                     f"{overlay},split=2[h][c];[c]{extra_vf}[s]")
            ffmpeg_cmd = [
                'ffmpeg', '-y',
                '-i', video_path,
                '-i', img_path,
                '-filter_complex', graph,
                *hooked_out,
                '-map', '[s]', '-map', '0:a?', *tail, extra_path,
            ]
        else:
            ffmpeg_cmd = _overlay_cmd(video_path, img_path, overlay, output_path)

        outputs = [] if lazy else [output_path]
        stages = [] if lazy else [("hook", output_path)]
        if also:
            if clean:
                outputs.append(also[1])
                stages.append(("ass", also[1]))
            if mark:
                outputs.append(mark[2])
                stages.append(("mark", mark[2]))
        import gpu_burn
        # The same pictures from the card when it can (gpu_burn.py), else ffmpeg.
        if not gpu_burn.burn(video_path, stages, hook=(img_path, overlay_x, overlay_y, duration),
                             ass_vf=also[0] if also else None,
                             mark=(mark[0], mark[1]) if also and mark else None,
                             video_size=(video_width, video_height)):
            result = _run_encode(ffmpeg_cmd, video_path, outputs)
            if result.returncode != 0 and not finished_before_crash(result, outputs):
                raise subprocess.CalledProcessError(result.returncode, ffmpeg_cmd,
                                                    result.stdout, result.stderr)
        if lazy:
            try:
                _write_recipe(output_path, video_path, img_path, overlay_x, overlay_y, duration)
                print(f"✅ Hook added to {also[1]} ({os.path.basename(output_path)} on demand)")
            except Exception as e:
                # No recipe, no on-demand file: encode the hooked picture now.
                print(f"⚠️ Hook recipe not kept ({e}); encoding {output_path} now")
                cmd = _overlay_cmd(video_path, img_path, overlay, output_path)
                done = _run_encode(cmd, video_path, [output_path])
                if done.returncode != 0 and not finished_before_crash(done, [output_path]):
                    raise subprocess.CalledProcessError(done.returncode, cmd,
                                                        done.stdout, done.stderr)
        else:
            print(f"✅ Hook added to {output_path}")
        if not clean:
            # Only the marked copy was encoded: keep how to make the clean one
            # (clean_twin.py). A failure here fails the pass like an encode.
            import clean_twin
            clean_twin.write_recipe(also[1], output_path, also[2])
        if placed:
            return {"position": "auto", "y": placed["y"], "scale": placed["scale"],
                    "height": round(box_h / video_height, 3)}
        return True

    except subprocess.TimeoutExpired:
        print("❌ FFmpeg hook overlay timed out after 1800s.")
        raise RuntimeError("FFmpeg hook overlay timed out after 1800s.")
    except subprocess.CalledProcessError as e:
        print(f"❌ FFmpeg Error: {e.stderr.decode() if e.stderr else 'Unknown'}")
        raise e
    except Exception as e:
        print(f"❌ Hook Gen Error: {e}")
        raise e
    finally:
        # Cleanup temp image
        if os.path.exists(hook_filename):
            os.remove(hook_filename)


# --- the hooked-only picture, encoded on demand -------------------------------

LAZY = os.environ.get("HOOK_LAZY", "1").strip() != "0"
RECIPE_PREFIX = ".hookrecipe_"


def _overlay_graph(x, y, duration):
    return (f"[0:v][1:v]overlay={x}:{y}"
            + (f":enable='between(t,0,{float(duration)})'" if duration else ""))


def _encode_tail():
    return ['-c:a', 'copy', *video_encode_args(QUALITY), *METADATA_SCRUB,
            '-movflags', '+faststart']


def _overlay_cmd(video_path, img_path, overlay, output_path):
    return ['ffmpeg', '-y', '-i', video_path, '-i', img_path,
            '-filter_complex', overlay, *_encode_tail(), output_path]


def _run_encode(cmd, video_path, outputs):
    return gpu_decode.run(
        lambda on_gpu: gpu_decode.on_card(cmd, video_path) if on_gpu else cmd,
        lambda c: subprocess.run(c, stdout=subprocess.PIPE, stderr=subprocess.PIPE,
                                 timeout=1800),
        ok=lambda r: r.returncode == 0 or finished_before_crash(r, outputs),
        path=video_path)


def recipe_paths(output_dir, hooked_name):
    """(json, png) holding how to encode ``hooked_name``, next to the clip."""
    base = os.path.join(output_dir, f"{RECIPE_PREFIX}{hooked_name}")
    return base + ".json", base + ".png"


def has_recipe(output_dir, hooked_name):
    return os.path.exists(recipe_paths(output_dir, hooked_name)[0])


def _write_recipe(output_path, video_path, img_path, x, y, duration):
    """Keep what it takes to encode ``output_path`` later: the overlay image
    and where it went. The source must sit in the same directory."""
    output_dir = os.path.dirname(output_path)
    if os.path.dirname(os.path.abspath(video_path)) != os.path.abspath(output_dir):
        raise ValueError("the hook's source must be next to its output")
    json_path, png_path = recipe_paths(output_dir, os.path.basename(output_path))
    shutil.copyfile(img_path, png_path)
    # The JSON last and atomically: a recipe whose JSON exists is whole (a
    # remote worker sends recipes while the job is still running).
    tmp = f"{json_path}.{uuid.uuid4().hex[:8]}.part"
    with open(tmp, "w") as f:
        json.dump({"source": os.path.basename(video_path), "x": x, "y": y,
                   "duration": duration}, f)
    os.replace(tmp, json_path)


def materialize(output_dir, hooked_name):
    """Encode ``hooked_name`` from its recipe if it is not on disk yet.

    True when the file exists afterwards. Safe to call concurrently: each
    call encodes to its own temporary name and renames it into place."""
    path = os.path.join(output_dir, hooked_name)
    if os.path.exists(path):
        return True
    json_path, png_path = recipe_paths(output_dir, hooked_name)
    try:
        with open(json_path) as f:
            r = json.load(f)
        source = os.path.join(output_dir, os.path.basename(r["source"]))
    except (OSError, ValueError, KeyError, TypeError):
        return False
    if not (os.path.exists(source) and os.path.exists(png_path)):
        return False
    # The recipe is a file: its numbers are read as numbers before they go
    # into a filter graph, whoever wrote it.
    try:
        x, y = int(r["x"]), int(r["y"])
        duration = float(r["duration"]) if r.get("duration") else None
    except (KeyError, TypeError, ValueError):
        return False
    if not (-20000 <= x <= 20000 and -20000 <= y <= 20000) or (
            duration is not None and not 0 < duration < 86400):
        return False
    tmp = os.path.join(output_dir, f".part_{uuid.uuid4().hex[:8]}_{hooked_name}")
    cmd = _overlay_cmd(source, png_path, _overlay_graph(x, y, duration), tmp)
    try:
        import gpu_burn
        if gpu_burn.burn(source, [("hook", tmp)], hook=(png_path, x, y, duration)):
            os.replace(tmp, path)
            return True
        result = _run_encode(cmd, source, [tmp])
        if result.returncode != 0 and not finished_before_crash(result, [tmp]):
            print(f"⚠️ Could not encode {hooked_name} from its recipe")
            return False
        os.replace(tmp, path)
        return True
    finally:
        if os.path.exists(tmp):
            os.remove(tmp)
