"""Stage 5: filter the traces and convert them to the SFT format with pixel coordinates.

Takes the single_turn and multi_turn outputs of generate_traces.py. A trace is dropped if
- the same question on the same image already has a trace (the one with fewer zoom_in calls is kept),
- it has no final answer,
- it makes more than --max_tool_calls zoom_in calls,
- two of its zoom_in calls use the same box, or one covers the whole image,
- it makes more than 4 calls and two consecutive calls on the same image overlap with IoU >= 0.7.

Each turn becomes "<think>\\n...\\n</think>\\n<tool_call>\\n{...}\\n</tool_call>" or
"<think>\\n...\\n</think>\\n<answer>\\n...\\n</answer>", the format of the zoom_in tool in verl and in eval/. Every
box, in the zoom_in arguments and where the text mentions it, is converted from [0, 1000] to pixel coordinates of
the image it refers to. The turns are stored in "sft_trace".

    python convert_traces.py --input data/logt/traces_single_turn.json data/logt/traces_multi_turn.json \\
        --image_dir data/sa1b --output data/logt/traces_converted.json
"""

import argparse
import collections
import json
import logging
import re

from utils.bbox import iou, rel1000_to_pixel, replace_bboxes
from utils.glm import parse_tool_call
from utils.image import MIN_CROP_PIXELS, crop, load_image, resize
from utils.runner import load_json, qa_key, save_json, setup_logging

logger = logging.getLogger(__name__)

BOX_TAG_PATTERN = re.compile(r"<\|begin_of_box\|>\s*\[([^\]]+)\]\s*<\|end_of_box\|>", re.DOTALL)


def drop_reason(entry, seen, max_tool_calls):
    """Why the trace is dropped, or None to keep it."""
    question = (entry["question"], entry["image_id"])
    if question in seen:
        return "duplicate question"
    seen.add(question)
    if entry["reasoning_trace"] is None or entry["prediction"] is None:
        return "no answer"
    tool_calls = entry["tool_calls"] or []
    if len(tool_calls) > max_tool_calls:
        return "too many tool calls"
    bboxes = [tuple(bbox) for bbox, _ in tool_calls]
    if len(set(bboxes)) != len(bboxes):
        return "repeated bbox"
    if (0, 0, 1000, 1000) in bboxes:
        return "zoom on whole image"
    if len(tool_calls) > 4:
        for (prev_bbox, prev_id), (bbox, image_id) in zip(tool_calls, tool_calls[1:]):
            if image_id == prev_id and iou(bbox, prev_bbox) >= 0.7:
                return "overlapping calls"
    return None


def convert_box_tags(text, image_size):
    """Replace GLM-4.5V's <|begin_of_box|>[x1, y1, x2, y2]<|end_of_box|> (in [0, 1000]) by pixel boxes.

    Other mentions of the same boxes, and of their coordinates on their own, are converted too.
    """
    mapping, converted = {}, []

    def _tag(match):
        bbox = [int(round(float(v.strip()))) for v in match.group(1).split(",")]
        assert len(bbox) == 4 and bbox[0] < bbox[2] and bbox[1] < bbox[3], f"invalid box tag: {bbox}"
        assert all(0 <= v <= 1000 for v in bbox), f"box tag outside [0, 1000]: {bbox}"
        pixel_bbox = rel1000_to_pixel(bbox, image_size)
        mapping.setdefault(tuple(bbox), pixel_bbox)
        converted.append(str(pixel_bbox))
        return _placeholder(len(converted) - 1)

    # The converted tags wait behind placeholders (no digits), so the mention pass cannot convert them twice.
    text = replace_bboxes(BOX_TAG_PATTERN.sub(_tag, text).strip(), mapping, coordinates=True)
    for i, box in enumerate(converted):
        text = text.replace(_placeholder(i), box)
    return text


def _placeholder(i):
    return chr(0xF0000 + i)  # a private-use character


def verify_format(response):
    """Check the joined turns: balanced tags, one answer at the end, valid zoom_in JSON calls."""
    counts = {
        tag: response.count(tag)
        for tag in ("<think>", "</think>", "<answer>", "</answer>", "<tool_call>", "</tool_call>")
    }
    if not (
        counts["<think>"] == counts["</think>"]
        and counts["<answer>"] == counts["</answer>"] == 1
        and counts["<tool_call>"] == counts["</tool_call>"]
    ):
        return False
    if counts["<tool_call>"] == 0:
        first_think, first_answer = response.find("<think>"), response.find("<answer>")
        return first_think != -1 and first_answer != -1 and first_think < first_answer
    if not response.find("<tool_call>") > response.find("</think>"):
        return False
    if response.find("<think>", response.find("</tool_call>")) == -1:
        return False
    if not response.find("<answer>") > response.find("</think>", response.find("</tool_call>")):
        return False
    start = response.find("<tool_call>")
    while start != -1:
        end = response.find("</tool_call>", start)
        try:
            call = json.loads(response[start + len("<tool_call>") : end].strip())
            bbox = call["arguments"]["bbox_2d"]
            if (
                call["name"] != "zoom_in"
                or not isinstance(bbox, list)
                or len(bbox) != 4
                or not all(isinstance(x, int) for x in bbox)
            ):
                return False
        except (ValueError, KeyError, TypeError):
            return False
        start = response.find("<tool_call>", end)
    return True


def convert(entry, image_dir):
    """The trace in the SFT format, with pixel boxes. Raises AssertionError if the trace is malformed."""
    image = resize(load_image(image_dir, entry["image_id"]), min_pixels=MIN_CROP_PIXELS)
    if "image_size" in entry:
        assert list(image.size) == list(entry["image_size"]), f"image size {image.size} != {entry['image_size']}"
    turns = entry["reasoning_trace"]
    if isinstance(turns, str):
        turns = [turns]

    sft_trace, bboxes, parents = [], [], []
    for turn in turns:
        if "<tool_call>" in turn:
            reasoning = turn.split("<tool_call>")[0].strip()
            bbox, parent = parse_tool_call(turn)
            assert bbox is not None, "unparsable tool call"
            assert bbox[0] < bbox[2] and bbox[1] < bbox[3], f"invalid bbox {bbox}"
            assert all(0 <= v <= 1000 for v in bbox), f"bbox outside [0, 1000]: {bbox}"
            assert bbox != [0, 0, 1000, 1000], "zoom on whole image"
            bboxes.append(bbox)
            parents.append(parent)
            call = {"name": "zoom_in", "arguments": {"image_id": parent, "bbox_2d": bbox}}
            sft_trace.append(f"<think>\n{reasoning}\n</think>\n<tool_call>\n{json.dumps(call)}\n</tool_call>")
        else:
            reasoning = turn.split("<answer>")[0].strip()
            answer = turn.split("<answer>")[1].split("</answer>")[0].strip()
            assert answer == entry["prediction"].strip(), "answer differs from prediction"
            if "<|begin_of_box|>" in reasoning:
                reasoning = convert_box_tags(reasoning, image.size)
            sft_trace.append(f"<think>\n{reasoning}\n</think>\n<answer>\n{answer}\n</answer>")

    # Execute the calls to get each box in pixels of the image it crops: image_id k is the crop of call k.
    images = [image]
    mapping = {}
    min_pixels = max(MIN_CROP_PIXELS, image.size[0] * image.size[1] // 10)
    for bbox, parent in zip(bboxes, parents):
        parent_image = images[parent]
        pixel_bbox = rel1000_to_pixel(bbox, parent_image.size)
        w, h = parent_image.size
        assert 0 <= pixel_bbox[0] < pixel_bbox[2] <= w and 0 <= pixel_bbox[1] < pixel_bbox[3] <= h, (
            f"empty crop {pixel_bbox}"
        )
        mapping[tuple(bbox)] = pixel_bbox
        images.append(crop(parent_image, pixel_bbox, min_pixels=min_pixels))

    sft_trace = [replace_bboxes(turn, mapping) for turn in sft_trace]
    assert verify_format("\n\n".join(sft_trace)), "invalid format"
    return sft_trace


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument(
        "--input", nargs="+", required=True, help="generate_traces.py single_turn / multi_turn output(s)"
    )
    parser.add_argument("--image_dir", required=True, help="SA-1B images")
    parser.add_argument("--output", required=True)
    parser.add_argument("--max_tool_calls", type=int, default=8, help="drop traces with more zoom_in calls")
    args = parser.parse_args()
    setup_logging()

    data = load_json(args.input)
    data.sort(key=lambda x: (x["image_id"], len(x.get("tool_calls") or [])))
    dropped = collections.Counter()
    seen = set()
    kept = []
    for entry in data:
        reason = drop_reason(entry, seen, args.max_tool_calls)
        if reason:
            dropped[reason] += 1
        else:
            kept.append(entry)
    logger.info(f"{len(kept)} of {len(data)} traces pass the filters; dropped: {dict(dropped)}")

    output = []
    for entry in sorted(kept, key=qa_key):
        try:
            output.append({**entry, "sft_trace": convert(entry, args.image_dir)})
        except Exception as e:
            dropped["conversion failed"] += 1
            logger.warning(f"[{entry['image_id']} {entry['qid']}] {e}")
    save_json(args.output, output)
    num_tool = sum(bool(e["tool_calls"]) for e in output)
    logger.info(
        f"Saved {len(output)} traces ({num_tool} with zoom_in, {len(output) - num_tool} without); dropped: {dict(dropped)}"
    )


if __name__ == "__main__":
    main()
