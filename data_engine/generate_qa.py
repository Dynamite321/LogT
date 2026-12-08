"""Stage 1: generate QA pairs on SA-1B images.

Candidate boxes are the SAM annotations that cover less than 1% of the image. One box gives a single-object
question; a pair of non-overlapping boxes gives a relation question (type "perception_multi"). For each box, the
QA generator (Qwen2.5-VL-72B-Instruct) sees the image with the box drawn in red and a context box drawn in blue,
the context crop, and the exact crop of the box, and writes two candidate QA pairs. The QA judge (GLM-4.5V)
compares the two candidates twice, with their order swapped. A candidate is accepted only if both judgments
accept it, and at most one of the two is accepted.

Per image, single boxes are tried until --sample_num questions are accepted, then pairs of boxes until
--pair_num more are accepted, or until the candidates run out.

Output: one entry per image, {"image_id", "image_size", "questions"}. image_size is the size of the resized image
that all boxes refer to. Each question holds "valid" (accepted or not), "question", "answer", "type",
"reference_bboxes", and the generator's and judge's reasoning. collect_qa.py turns this into a flat list of the
accepted questions.

    python generate_qa.py --image_dir data/sa1b --output data/logt/qa_raw.json

Servers: QA_GENERATOR_BASE (several comma-separated URLs are used in turn) and VLM_BASE, see utils/llm.py.
"""

import argparse
import json
import logging
import os
import random
from concurrent.futures import ThreadPoolExecutor

from PIL import Image, ImageDraw

from prompts.qa import QA_GEN_PROMPT, QA_JUDGE_PROMPT
from utils.bbox import (
    context_bbox,
    denormalize_bbox,
    iou,
    normalize_bbox,
    pixel_to_rel1000,
)
from utils.image import crop, encode_image, resize
from utils.llm import (
    build_messages,
    check_servers,
    get_client,
    get_clients,
    strip_box_tokens,
)
from utils.runner import run_tasks, setup_logging, shard

logger = logging.getLogger(__name__)

MAX_AREA = 0.01  # candidate boxes cover less than 1% of the image
TINY_AREA = 0.0005  # context crops are 10x the box below this area, 5x above
NUM_CANDIDATES = 2  # QA candidates per box (or pair of boxes); the judge compares them
JPEG_QUALITY = 95
# A question that names the annotations instead of the objects is rejected.
LEAK_WORDS = ("crop", "highlight", "bounding box", "region", "marked", "selected", "red box")
NO_JUDGMENT = {"Q1": False, "Q2": False, "final_selection": "None"}


def parse_json_object(text):
    return json.loads(text[text.find("{") : text.rfind("}") + 1])


def _box_lines(i, box):
    return (
        f"Bounding box {i + 1}: {box}\n"
        f"Larger cropped image that includes {box}: <image>\n"
        f"Cropped image that corresponds to {box}: <image>\n"
    )


def build_inputs(image, bboxes, context_factor):
    """Images and text the generator and the judge see for a box (or a pair of boxes).

    The generator is given pixel boxes (Qwen2.5-VL's convention), the judge boxes normalized to [0, 1000]
    (GLM-4.5V's convention).
    """
    w, h = image.size
    marked = image.copy()
    draw = ImageDraw.Draw(marked)
    gen_text = f"Input image: <image>\nInput image size: {w}x{h}\n"
    judge_text = f"Input image: <image>\nInput image size: {w}x{h}\n"
    crops = []
    for i, bbox in enumerate(bboxes):
        bbox_w, bbox_h = bbox[2] - bbox[0], bbox[3] - bbox[1]
        # Long thin boxes get half the context, so the context crop is not mostly background.
        factor = context_factor / 2 if bbox_w / bbox_h <= 1 / 3 or bbox_w / bbox_h >= 3 else context_factor
        ctx_bbox = context_bbox(bbox, (w, h), factor)
        draw.rectangle(bbox, outline="red", width=3)
        draw.rectangle(ctx_bbox, outline="blue", width=3)

        # Both crops come from the unmarked image; the box is drawn on the context crop after resizing.
        exact_crop = crop(image, bbox, min_pixels=h * w // 10)
        ctx_crop = image.crop(ctx_bbox)
        ctx_size = ctx_crop.size
        ctx_crop = resize(ctx_crop, min_pixels=h * w // 10)
        bbox_in_ctx = [bbox[0] - ctx_bbox[0], bbox[1] - ctx_bbox[1], bbox[2] - ctx_bbox[0], bbox[3] - ctx_bbox[1]]
        ImageDraw.Draw(ctx_crop).rectangle(
            denormalize_bbox(normalize_bbox(bbox_in_ctx, ctx_size), ctx_crop.size), outline="red", width=3
        )
        crops += [ctx_crop, exact_crop]

        gen_text += _box_lines(i, bbox)
        judge_text += _box_lines(i, pixel_to_rel1000(bbox, (w, h)))

    gen_prompt = "Please generate a question and answer using the following input image and its annotations."
    if len(bboxes) > 1:
        gen_prompt += (
            ' The question must involve objects from both bounding boxes, and its type must be "perception_multi".'
        )
    gen_prompt += (
        "\n" + gen_text + "\nIMPORTANT:\n"
        "1. The question must specify objects with clear identifying details, not just vague spatial terms "
        '(e.g., "in the center", "on the far right").\n'
        '2. Do not use terms like "bounding box" or "region" to describe objects in the question.'
    )
    encoded = [encode_image(im, quality=JPEG_QUALITY) for im in [marked] + crops]
    return gen_prompt.strip(), judge_text, encoded, [marked] + crops


def generate_candidate(client, messages, seed, bboxes):
    """One QA candidate, or None if it is invalid or breaks a format rule."""
    try:
        content, reasoning = client.chat(messages, temperature=0.8, seed=seed, thinking=True)
        qa = parse_json_object(content)
        if not qa["valid"]:
            return None
        qa["type"] = qa["type"].lower()
        answer = str(qa["answer"])
        if len(answer) > 50 or "none" in answer.lower() or "nothing" in answer.lower():
            return None
        if (len(bboxes) == 2) != (qa["type"] == "perception_multi"):
            return None
        if qa["type"] == "ocr" and len(answer.strip()) == 1:
            return None
        if any(word in qa["question"] for word in LEAK_WORDS):
            return None
        qa["reference_bboxes"] = bboxes
        qa["gen_reasoning"] = reasoning
        return qa
    except Exception:
        return None


def judge_once(client, candidates, judge_text, encoded, swap):
    """One judgment of the two candidates, shown in their order (swap=False) or reversed (swap=True)."""
    first, second = (candidates[1], candidates[0]) if swap else (candidates[0], candidates[1])
    prompt = (
        judge_text
        + f"\nQ1: {first['question']}\nA1: {first['answer']}\nType of Q1: {first['type']}"
        + f"\n\nQ2: {second['question']}\nA2: {second['answer']}\nType of Q2: {second['type']}"
        + "\n\nPlease examine the two QA pairs and decide which, if any, is valid and better. "
        + 'If both are invalid, select "None".'
    )
    try:
        content, reasoning = client.chat(
            build_messages(QA_JUDGE_PROMPT, prompt.strip(), encoded), temperature=0.6, thinking=True
        )
        result = parse_json_object(strip_box_tokens(content))
        if swap:
            result["Q1"], result["Q2"] = result["Q2"], result["Q1"]
            result["final_selection"] = {"Q1": "Q2", "Q2": "Q1"}.get(
                result["final_selection"], result["final_selection"]
            )
        if result["final_selection"] is None:
            result["final_selection"] = "None"
        selection = result["final_selection"]
        if selection == "None":
            assert not result["Q1"] and not result["Q2"]
        elif selection in ("Q1", "Q2"):
            assert result[selection]
        return result, reasoning
    except Exception:
        return dict(NO_JUDGMENT), None


def combine_judgments(judgments):
    """Final selection ("Q1", "Q2" or "None") from the two judgments, and the reasoning that goes with it."""
    (first, reasoning), (second, _) = judgments
    if first["final_selection"] == "None" or second["final_selection"] == "None":
        return "None", reasoning
    if first["final_selection"] == second["final_selection"]:
        return first["final_selection"], reasoning
    # The judgments chose differently: keep a candidate only if both found it valid.
    if first["Q1"] and second["Q1"]:
        return "Q1", reasoning
    if first["Q2"] and second["Q2"]:
        return "Q2", reasoning
    return "None", None


def generate_and_judge(image, bboxes, context_factor, call_id, debug_dir):
    """Two QA candidates for the box(es), each marked valid or not by the judge; None if generation failed."""
    image_id, idx = call_id
    try:
        gen_prompt, judge_text, encoded, shown = build_inputs(image, bboxes, context_factor)
        messages = build_messages(QA_GEN_PROMPT, gen_prompt, encoded)
        generators = get_clients("qa_generator")
        with ThreadPoolExecutor(max_workers=NUM_CANDIDATES) as executor:
            candidates = list(
                executor.map(
                    lambda seed: generate_candidate(generators[seed % len(generators)], messages, seed, bboxes),
                    range(NUM_CANDIDATES),
                )
            )
        if any(c is None for c in candidates):
            return None

        judge = get_client("vlm")
        with ThreadPoolExecutor(max_workers=2) as executor:
            judgments = list(
                executor.map(lambda swap: judge_once(judge, candidates, judge_text, encoded, swap), (False, True))
            )
    except Exception as e:
        logger.error(f"[{image_id}] generation failed: {e}")
        return None

    selection, reasoning = combine_judgments(judgments)
    for i, candidate in enumerate(candidates):
        candidate["judge"] = selection
        candidate["judge_reasoning"] = reasoning
        candidate["valid"] = selection == f"Q{i + 1}"
    logger.info(
        f"[{image_id}] judge={selection} | Q1: {candidates[0]['question'][:80]!r} | Q2: {candidates[1]['question'][:80]!r}"
    )

    if debug_dir and selection != "None":
        for j, im in enumerate(shown):
            im.save(os.path.join(debug_dir, f"{image_id}_{idx}_{j}.jpg"))
    return candidates


def process_image(task):
    image_id = task["image_id"]
    rng = random.Random(f"{task['seed']}-{image_id}")
    try:
        image = Image.open(task["image_path"]).convert("RGB")
        orig_size = image.size
        image = resize(image)
        with open(task["annotation_path"]) as f:
            annotations = json.load(f)["annotations"]
    except Exception as e:
        logger.error(f"[{image_id}] cannot load image or annotations: {e}")
        return None

    # SA-1B boxes are [x, y, w, h] in the original image; map them to the resized image.
    candidates = []
    for annotation in annotations:
        x, y, bw, bh = annotation["bbox"]
        area = bw * bh / orig_size[0] / orig_size[1]
        bbox = denormalize_bbox(normalize_bbox([int(x), int(y), int(x + bw), int(y + bh)], orig_size), image.size)
        if area < MAX_AREA and bbox[2] > bbox[0] and bbox[3] > bbox[1]:
            candidates.append((bbox, area))
    rng.shuffle(candidates)

    questions = []
    num_calls = 0

    def run_batch(jobs):
        """jobs: [(bboxes, context_factor)], run in parallel. Returns the number of accepted questions."""
        nonlocal num_calls
        with ThreadPoolExecutor(max_workers=len(jobs)) as executor:
            futures = [
                executor.submit(generate_and_judge, image, bboxes, factor, (image_id, num_calls + i), task["debug_dir"])
                for i, (bboxes, factor) in enumerate(jobs)
            ]
            results = [f.result() for f in futures]
        num_calls += len(jobs)
        accepted = 0
        for result in results:
            for qa in result or []:
                questions.append(qa)
                accepted += qa["valid"]
        return accepted

    # Single-object questions.
    num_single = 0
    batch_size = task["bbox_batch_size"]
    for start in range(0, len(candidates), batch_size):
        if num_single >= task["sample_num"]:
            break
        batch = candidates[start : start + batch_size]
        num_single += run_batch([([bbox], 10 if area < TINY_AREA else 5) for bbox, area in batch])

    # Relation questions on random pairs of non-overlapping boxes.
    num_valid = num_single
    visited = set()
    tried = 0
    while num_valid < task["sample_num"] + task["pair_num"] and tried < len(candidates) and len(candidates) >= 2:
        pairs = []
        attempts = 0
        while len(pairs) < batch_size and tried + len(pairs) < len(candidates) and attempts < len(candidates) * 3:
            attempts += 1
            i, j = rng.sample(range(len(candidates)), 2)
            if (min(i, j), max(i, j)) in visited:
                continue
            visited.add((min(i, j), max(i, j)))
            pair = [candidates[i][0], candidates[j][0]]
            if iou(pair[0], pair[1]) > 0:
                continue
            pairs.append(pair)
        if not pairs:
            break
        num_valid += run_batch([(pair, 5) for pair in pairs])
        tried += len(pairs)

    logger.info(
        f"[{image_id}] {num_valid} accepted ({num_single} single + {num_valid - num_single} pair) of {len(questions)} generated"
    )
    return {"image_id": image_id, "image_size": list(image.size), "questions": questions}


def count_valid(results):
    return sum(qa["valid"] for entry in results for qa in entry["questions"])


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--image_dir", required=True, help="SA-1B images, <image_id>.jpg")
    parser.add_argument(
        "--annotation_dir", default=None, help="SA-1B annotations, <image_id>.json (default: --image_dir)"
    )
    parser.add_argument("--output", required=True, help="output JSON; an existing file is resumed")
    parser.add_argument(
        "--sample_num", type=int, default=2, help="accepted single-object questions to aim for per image"
    )
    parser.add_argument("--pair_num", type=int, default=2, help="accepted relation questions to aim for per image")
    parser.add_argument(
        "--bbox_batch_size", type=int, default=4, help="boxes (or pairs) of an image processed in parallel"
    )
    parser.add_argument(
        "--max_valid_questions",
        type=int,
        default=10000,
        help="stop after this many accepted questions in total, split evenly across shards",
    )
    parser.add_argument("--num_workers", type=int, default=8, help="images processed in parallel")
    parser.add_argument("--shard_idx", type=int, default=0)
    parser.add_argument("--num_shards", type=int, default=1)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument(
        "--debug_image_dir", default=None, help="save the images shown to the models for accepted questions"
    )
    args = parser.parse_args()
    setup_logging()

    annotation_dir = args.annotation_dir or args.image_dir
    image_ids = sorted(f[: -len(".jpg")] for f in os.listdir(args.image_dir) if f.endswith(".jpg"))
    image_ids = shard(image_ids, args.shard_idx, args.num_shards)
    max_valid = args.max_valid_questions // args.num_shards
    if args.debug_image_dir:
        os.makedirs(args.debug_image_dir, exist_ok=True)

    tasks = [
        {
            "image_id": image_id,
            "image_path": os.path.join(args.image_dir, f"{image_id}.jpg"),
            "annotation_path": os.path.join(annotation_dir, f"{image_id}.json"),
            "sample_num": args.sample_num,
            "pair_num": args.pair_num,
            "bbox_batch_size": args.bbox_batch_size,
            "seed": args.seed,
            "debug_dir": args.debug_image_dir,
        }
        for image_id in image_ids
    ]
    check_servers("qa_generator", "vlm")
    results = run_tasks(
        process_image,
        tasks,
        args.output,
        key=lambda x: x["image_id"],
        num_workers=args.num_workers,
        should_stop=lambda results: count_valid(results) >= max_valid,
        desc="Images",
    )
    logger.info(f"{count_valid(results)} accepted questions on {len(results)} images")


if __name__ == "__main__":
    main()
