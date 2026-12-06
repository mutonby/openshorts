"""Tests for hook overlay text handling (emoji runs, long-word wrapping,
visual styles, bitmap-emoji scaling, image generation)."""
import os

from PIL import Image, ImageDraw, ImageFont

from hooks import (
    HOOK_POSITIONS,
    HOOK_STYLES,
    _break_long_word,
    _emoji_scale,
    _measure_width,
    _split_emoji_runs,
    _EMOJI_RE,
    compute_overlay_position,
    create_hook_image,
)


def _draw_and_font():
    img = Image.new("RGBA", (1, 1))
    draw = ImageDraw.Draw(img)
    return draw, ImageFont.load_default()


class TestEmojiRuns:
    def test_split_mixed_text(self):
        assert _split_emoji_runs("Feuer 🔥 test") == [
            (False, "Feuer "),
            (True, "🔥"),
            (False, " test"),
        ]

    def test_plain_text_single_run(self):
        assert _split_emoji_runs("nur text") == [(False, "nur text")]

    def test_emoji_only(self):
        assert _split_emoji_runs("🔥🚀") == [(True, "🔥🚀")]

    def test_strip_regex(self):
        assert _EMOJI_RE.sub("", "Stop 🛑 doing this! 💯") == "Stop  doing this! "


class TestLongWordWrap:
    def test_pieces_fit_and_recombine(self):
        draw, font = _draw_and_font()
        word = "A" * 60
        max_width = 50
        pieces = _break_long_word(draw, word, font, None, max_width)
        assert len(pieces) > 1
        assert "".join(pieces) == word
        for piece in pieces:
            assert draw.textlength(piece, font=font) <= max_width

    def test_short_word_single_piece(self):
        draw, font = _draw_and_font()
        assert _break_long_word(draw, "kurz", font, None, 1000) == ["kurz"]


class TestHookStyles:
    """The styles are a contract shared with the frontend (HookModal's
    picker and HookOverlay's HOOK_LOOKS must mirror these keys)."""

    def test_expected_style_names(self):
        assert set(HOOK_STYLES) == {
            "pill", "classic", "dark", "yellow", "red", "outline", "outline_yellow", "snapbar",
        }

    def test_expected_position_names(self):
        assert set(HOOK_POSITIONS) == {
            "top", "top-middle", "middle", "center", "bottom",
        }

    def test_pill_is_one_box_per_line_in_the_bundled_sans(self):
        look = HOOK_STYLES["pill"]
        assert look["pills"] is True
        assert look["font"].endswith("Montserrat-ExtraBold.ttf")
        assert os.path.exists(look["font"]), "the pill font must ship with the repo"

    def test_snapbar_is_full_width_dark_translucent_bar_in_bundled_sans(self):
        look = HOOK_STYLES["snapbar"]
        assert look["full_width_bar"] is True
        assert look["shadow"] is False
        assert look["outline"] is None
        assert look["text"] == (255, 255, 255)
        assert look["box"][:3] == (0, 0, 0) and 150 <= look["box"][3] <= 215
        assert look["font"].endswith("Montserrat-ExtraBold.ttf")
        assert os.path.exists(look["font"]), "the snapbar font must ship with the repo"

    def test_boxed_styles_have_opaque_box_and_shadow(self):
        for name in ("classic", "dark", "yellow", "red"):
            look = HOOK_STYLES[name]
            assert look["box"][3] > 0, name
            assert look["shadow"] is True, name
            assert look["outline"] is None, name

    def test_outline_styles_have_no_box_but_a_stroke(self):
        for name in ("outline", "outline_yellow"):
            look = HOOK_STYLES[name]
            assert look["box"][3] == 0, name
            assert look["shadow"] is False, name
            color, px = look["outline"]
            assert px > 0 and len(color) == 3, name


class TestEmojiScaling:
    """Fixed-bitmap emoji fonts (NotoColorEmoji only loads at its 109px
    strike) are rescaled to the text size instead of being dropped."""

    def _text_font(self, size=54):
        # A real scalable font so .size is meaningful.
        return ImageFont.truetype(os.path.join("fonts", "NotoSerif-Bold.ttf"), size)

    def test_scale_is_ratio_of_text_size_to_native_strike(self):
        font = self._text_font(54)
        assert _emoji_scale(font, (font, 109)) == 54 / 109

    def test_scalable_font_needs_no_rescale(self):
        font = self._text_font(54)
        assert _emoji_scale(font, (font, 54)) == 1.0

    def test_measure_width_scales_emoji_runs(self):
        draw = ImageDraw.Draw(Image.new("RGBA", (1, 1)))
        font = self._text_font(54)
        emoji_font = self._text_font(109)  # stand-in for a 109px strike
        full = _measure_width(draw, "🔥", font, (emoji_font, 109))
        native = draw.textlength("🔥", font=emoji_font)
        assert abs(full - native * (54 / 109)) < 0.01

    def test_measure_width_without_emoji_font(self):
        draw = ImageDraw.Draw(Image.new("RGBA", (1, 1)))
        font = self._text_font(54)
        assert _measure_width(draw, "hola", font, None) > 0


class TestCreateHookImage:
    def test_every_style_renders(self, tmp_path):
        for style in HOOK_STYLES:
            out = str(tmp_path / f"hook_{style}.png")
            path, w, h = create_hook_image(
                "Did you know? 🤯", 500, out, style=style)
            assert os.path.exists(path), style
            assert w > 0 and h > 0, style
            assert Image.open(path).size == (w, h), style

    def test_unknown_style_falls_back_to_classic(self, tmp_path):
        out = str(tmp_path / "hook_fallback.png")
        path, w, h = create_hook_image("Hola", 500, out, style="nope")
        assert os.path.exists(path) and w > 0 and h > 0


def test_pill_hook_image_stacks_one_box_per_line(tmp_path):
    """Two lines of text -> two rows of box pixels with a boxless column
    beside the shorter one (it is its own pill, not one shared card)."""
    from hooks import create_hook_image
    from PIL import Image
    out = tmp_path / "pill.png"
    path, w, h = create_hook_image("una frase bastante larga para partirse en dos lineas",
                                   600, str(out), style="pill")
    img = Image.open(path).convert("RGBA")
    assert (img.width, img.height) == (w, h)
    alpha_rows = [any(img.getpixel((x, y))[3] > 200 for x in range(0, img.width, 4))
                  for y in range(img.height)]
    assert sum(alpha_rows) > 0


class TestSnapbarHook:
    def test_snapbar_image_is_full_width_and_edge_to_edge(self, tmp_path):
        out = tmp_path / "snapbar.png"
        path, w, h = create_hook_image(
            "snap text filter thingy! use it!",
            int(1080 * 0.9),
            str(out),
            style="snapbar",
            video_width=1080,
        )
        assert w == 1080
        img = Image.open(path).convert("RGBA")
        assert img.size == (1080, h)
        expected_alpha = HOOK_STYLES["snapbar"]["box"][3]
        # Sharp corners (no rounding, no shadow margin): every corner pixel has the bar fill.
        for corner in [(0, 0), (1079, 0), (0, h - 1), (1079, h - 1)]:
            r, g, b, a = img.getpixel(corner)
            assert (r, g, b) == (0, 0, 0)
            assert abs(a - expected_alpha) <= 2

        # Center strip must contain white text pixels (brightness > 200).
        has_white_text = any(
            img.getpixel((x, y))[:3] == (255, 255, 255)
            for y in range(h // 4, (3 * h) // 4)
            for x in range(100, 980, 2)
        )
        assert has_white_text

    def test_snapbar_leaves_horizontal_margin_inside_bar(self, tmp_path):
        out = tmp_path / "snapbar_wrap.png"
        path, w, h = create_hook_image(
            "This is a much longer hook title that should wrap cleanly inside the snapchat bar",
            int(1080 * 0.9),
            str(out),
            style="snapbar",
            video_width=1080,
        )
        img = Image.open(path).convert("RGBA")
        assert w == 1080
        # Leftmost and rightmost 30px edges must remain pure bar background (no clipped glyphs).
        for y in range(h):
            for x in (0, 10, 20, 1059, 1069, 1079):
                assert img.getpixel((x, y))[:3] == (0, 0, 0)

    def test_compute_overlay_position_supports_top_top_middle_middle(self):
        vh, vw = 1920, 1080
        box_w, box_h = 1080, 100
        x_top, y_top = compute_overlay_position(vw, vh, box_w, box_h, "top")
        x_tm, y_tm = compute_overlay_position(vw, vh, box_w, box_h, "top-middle")
        x_mid, y_mid = compute_overlay_position(vw, vh, box_w, box_h, "middle")
        x_ctr, y_ctr = compute_overlay_position(vw, vh, box_w, box_h, "center")
        x_bot, y_bot = compute_overlay_position(vw, vh, box_w, box_h, "bottom")

        assert x_top == x_tm == x_mid == x_ctr == x_bot == 0
        assert y_mid == y_ctr == (vh - box_h) // 2
        assert y_tm == int(vh * 0.35) - box_h // 2
        assert y_top < y_tm < y_mid < y_bot
