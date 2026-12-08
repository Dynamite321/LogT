"""Image helpers: loading, Qwen2.5-VL resizing, cropping, base64 encoding and coordinate rulers."""

import base64
import math
import os
from io import BytesIO

from PIL import Image, ImageDraw, ImageFont
from qwen_vl_utils import smart_resize

# Qwen2.5-VL resizes images to multiples of 28 pixels. MAX_PIXELS caps the full image at 8192 visual tokens.
FACTOR = 28
MAX_PIXELS = 8192 * 28 * 28
MIN_CROP_PIXELS = 112 * 112


def load_image(image_dir, image_id):
    return Image.open(os.path.join(image_dir, f"{image_id}.jpg")).convert("RGB")


def resize(image, min_pixels=None, max_pixels=MAX_PIXELS):
    """Resize to the size Qwen2.5-VL would use (multiples of 28, area within [min_pixels, max_pixels])."""
    w, h = image.size
    kwargs = {"factor": FACTOR, "max_pixels": max_pixels}
    if min_pixels is not None:
        kwargs["min_pixels"] = min_pixels
    new_h, new_w = smart_resize(h, w, **kwargs)
    if (new_w, new_h) != (w, h):
        image = image.resize((new_w, new_h), Image.Resampling.LANCZOS)
    return image


def crop(image, bbox, min_pixels):
    """Crop a pixel box and upscale it to at least min_pixels."""
    return resize(image.crop(bbox), min_pixels=min_pixels)


def encode_image(image, quality=90):
    """PIL image -> base64 JPEG string."""
    buffered = BytesIO()
    image.convert("RGB").save(buffered, format="JPEG", quality=quality)
    return base64.b64encode(buffered.getvalue()).decode("utf-8")


def draw_boxes(image, bboxes, color="red", width=3):
    """Draw boxes on a copy of the image."""
    image = image.copy()
    draw = ImageDraw.Draw(image)
    for bbox in bboxes:
        draw.rectangle(bbox, outline=color, width=width)
    return image


def _frange(start, stop, step):
    if step is None or step <= 0:
        return []
    n = int(math.floor((stop - start) / step + 1e-9)) + 1
    return [start + i * step for i in range(n) if start + i * step <= stop + 1e-9]


def _text_size(draw, text, font):
    left, top, right, bottom = draw.textbbox((0, 0), text, font=font)
    return right - left, bottom - top


def _load_font(font_size):
    try:
        return ImageFont.truetype("DejaVuSans.ttf", font_size)
    except OSError:
        try:
            return ImageFont.truetype("/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf", font_size)
        except OSError:
            return ImageFont.load_default()


def add_rulers(
    img, major=50, minor=10, label_stride=100, sides=("top", "left"), rel_max=1000, font_size=20, fill=(255, 0, 0)
):
    """Draw [0, rel_max] coordinate rulers inside the image on the given sides, without changing its size.

    GLM-4.5V reads and writes boxes normalized to [0, 1000]; the rulers help it pick coordinates on the image it
    zooms into next.
    """
    w, h = img.size
    out = img.copy()
    draw = ImageDraw.Draw(out)
    font = _load_font(font_size)

    tick_len_major = int(font_size * 0.6)
    tick_len_minor = max(2, int(font_size * 0.3))
    line_width = max(1, font_size // 10)
    label_gap = 2

    def x_to_px(xu):
        return int(round(min(w - 1, max(0, xu / rel_max * (w - 1)))))

    def y_to_px(yu):
        return int(round(min(h - 1, max(0, yu / rel_max * (h - 1)))))

    def fmt(v):
        return str(int(round(v))) if abs(v - round(v)) < 1e-6 else f"{v:.1f}"

    def is_label(v):
        r = v % label_stride
        return r < 1e-6 or abs(label_stride - r) < 1e-6

    ticks = _frange(0, rel_max, major)
    minors = _frange(0, rel_max, minor) if minor else []

    for side in sides:
        if side in ("top", "bottom"):
            y0 = 0 if side == "top" else h - 1
            tick_dir = 1 if side == "top" else -1
            draw.line([(0, y0), (w - 1, y0)], fill=fill, width=line_width)
            for xu in ticks:
                x = x_to_px(xu)
                draw.line([(x, y0), (x, y0 + tick_dir * tick_len_major)], fill=fill, width=line_width)
                if is_label(xu):
                    txt = fmt(xu)
                    tw, th = _text_size(draw, txt, font)
                    tx = max(0, min(w - tw, x - tw / 2))
                    ty = y0 + tick_len_major + label_gap if side == "top" else y0 - tick_len_major - th - label_gap
                    draw.text((tx, ty), txt, fill=fill, font=font)
            for xu in minors:
                if any(abs(xu - m) < 1e-9 for m in ticks):
                    continue
                x = x_to_px(xu)
                draw.line([(x, y0), (x, y0 + tick_dir * tick_len_minor)], fill=fill, width=line_width)
        elif side in ("left", "right"):
            x0 = 0 if side == "left" else w - 1
            tick_dir = 1 if side == "left" else -1
            draw.line([(x0, 0), (x0, h - 1)], fill=fill, width=line_width)
            for yu in ticks:
                y = y_to_px(yu)
                draw.line([(x0, y), (x0 + tick_dir * tick_len_major, y)], fill=fill, width=line_width)
                if is_label(yu):
                    txt = fmt(yu)
                    tw, th = _text_size(draw, txt, font)
                    tx = x0 + tick_len_major + label_gap if side == "left" else x0 - tick_len_major - tw - label_gap
                    ty = max(0, min(h - th, y - th / 2))
                    draw.text((tx, ty), txt, fill=fill, font=font)
            for yu in minors:
                if any(abs(yu - m) < 1e-9 for m in ticks):
                    continue
                y = y_to_px(yu)
                draw.line([(x0, y), (x0 + tick_dir * tick_len_minor, y)], fill=fill, width=line_width)
        else:
            raise ValueError(f"unknown side: {side}")
    return out
