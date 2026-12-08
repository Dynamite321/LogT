"""Bounding-box helpers. Boxes are [x1, y1, x2, y2] with (x1, y1) the top-left corner.

Three coordinate systems appear in the pipeline:
- pixel boxes in the resized image (what the QA generator and the SFT data use),
- boxes normalized to [0, 1] (normalize_bbox / denormalize_bbox),
- boxes normalized to [0, 1000] (what GLM-4.5V reads and writes).
"""

import re
from math import ceil, floor


def normalize_bbox(bbox, image_size):
    """Pixel box -> box normalized to [0, 1]."""
    x1, y1, x2, y2 = bbox
    w, h = image_size
    return [x1 / w, y1 / h, x2 / w, y2 / h]


def denormalize_bbox(bbox, image_size):
    """Box normalized to [0, 1] -> pixel box, rounded outwards and clipped to the image."""
    x1, y1, x2, y2 = bbox
    w, h = image_size
    x1, y1, x2, y2 = floor(x1 * w), floor(y1 * h), ceil(x2 * w), ceil(y2 * h)
    return [max(0, x1), max(0, y1), min(w, x2), min(h, y2)]


def rel1000_to_pixel(bbox, image_size):
    """Box normalized to [0, 1000] -> pixel box."""
    return denormalize_bbox([v / 1000 for v in bbox], image_size)


def pixel_to_rel1000(bbox, image_size):
    """Pixel box -> box normalized to [0, 1000] (truncated to integers)."""
    w, h = image_size
    return [int(1000 * bbox[0] / w), int(1000 * bbox[1] / h), int(1000 * bbox[2] / w), int(1000 * bbox[3] / h)]


def iou(bbox_a, bbox_b):
    """Intersection over union."""
    if not bbox_a or not bbox_b or len(bbox_a) != 4 or len(bbox_b) != 4:
        return 0.0
    xa, ya = max(bbox_a[0], bbox_b[0]), max(bbox_a[1], bbox_b[1])
    xb, yb = min(bbox_a[2], bbox_b[2]), min(bbox_a[3], bbox_b[3])
    intersection = max(0, xb - xa) * max(0, yb - ya)
    area_a = (bbox_a[2] - bbox_a[0]) * (bbox_a[3] - bbox_a[1])
    area_b = (bbox_b[2] - bbox_b[0]) * (bbox_b[3] - bbox_b[1])
    union = area_a + area_b - intersection
    return intersection / union if union > 0 else 0.0


def enlarge_bbox(bbox, image_size, factor):
    """Scale a box about its center by `factor`, rounded outwards and clipped to image_size."""
    if factor == 1:
        return list(bbox)
    x1, y1, x2, y2 = bbox
    cx, cy = (x1 + x2) / 2.0, (y1 + y2) / 2.0
    w, h = (x2 - x1) * factor, (y2 - y1) * factor
    new_bbox = [floor(cx - w / 2.0), floor(cy - h / 2.0), ceil(cx + w / 2.0), ceil(cy + h / 2.0)]
    return [max(0, new_bbox[0]), max(0, new_bbox[1]), min(image_size[0], new_bbox[2]), min(image_size[1], new_bbox[3])]


def context_bbox(bbox, image_size, factor):
    """Square box `factor` times the longer side of `bbox`, centered on it and clipped to the image."""
    w, h = image_size
    bbox_w, bbox_h = bbox[2] - bbox[0], bbox[3] - bbox[1]
    cx, cy = bbox[0] + bbox_w / 2, bbox[1] + bbox_h / 2
    length = max(bbox_w, bbox_h) * factor
    return [
        int(max(cx - length / 2, 0)),
        int(max(cy - length / 2, 0)),
        int(min(cx + length / 2, w)),
        int(min(cy + length / 2, h)),
    ]


# A box ("12, 40, 300, 512", as in "[12, 40, 300, 512]") or a single number. The lookarounds keep both from
# matching part of a longer number.
_BOX_OR_NUMBER = re.compile(r"(?<![\d.])(\d+)\s*,\s*(\d+)\s*,\s*(\d+)\s*,\s*(\d+)(?![\d.])|(?<![\d.])(\d+)(?![\d.])")


def replace_bboxes(text, mapping, coordinates=False):
    """Rewrite each box of `mapping` (old box -> new box) where `text` mentions it, in one pass.

    A box is matched as four comma-separated integers, so other numbers are left alone. With coordinates=True, a
    coordinate of an old box that appears on its own (e.g. "its left edge is at 120") is rewritten as well; if two
    boxes share a coordinate value, the first box in `mapping` decides. Text written by a replacement is never
    replaced again.
    """
    if not mapping:
        return text
    boxes = {tuple(old): list(new) for old, new in mapping.items()}
    numbers = {}
    if coordinates:
        for old, new in boxes.items():
            for old_value, new_value in zip(old, new):
                numbers.setdefault(old_value, new_value)

    def _number(digits):
        return str(numbers.get(int(digits), digits))

    def _sub(match):
        if match.group(1) is None:  # a single number
            return _number(match.group(5)) if coordinates else match.group(0)
        key = tuple(int(g) for g in match.group(1, 2, 3, 4))
        if key in boxes:
            return ", ".join(str(v) for v in boxes[key])
        if not coordinates:
            return match.group(0)
        return re.sub(r"\d+", lambda m: _number(m.group(0)), match.group(0))

    return _BOX_OR_NUMBER.sub(_sub, text)
