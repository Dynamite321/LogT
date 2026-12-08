"""Stage 4: write reasoning traces with GLM-4.5V.

Questions with avg@8 = 1 (--easy_threshold) get a single-turn trace that answers directly. The others get a
multi-turn trace with zoom_in calls that follows a logical chain. Four steps, run in this order:

  caption      GLM-4.5V describes each image. The caption is only used to plan the exhaustive-search chain.
  chain        gpt-oss-120b writes a multi-hop chain and an exhaustive-search chain without seeing the image.
               GLM-4.5V picks one of them twice, with the chains in swapped order. The search chain is used only
               if both picks choose it.
  multi_turn   GLM-4.5V writes the trace one turn at a time, following the chain. Each zoom_in call is executed
               and the crop is returned to it before the next turn.
  single_turn  GLM-4.5V answers the easy questions directly.

GLM-4.5V sees the reference boxes drawn in red and their crops, and is told not to mention them. Its zoom_in
boxes are normalized to [0, 1000] and enlarged by 10% before they are executed. convert_traces.py turns the
traces into the SFT format with pixel coordinates.

    python generate_traces.py caption --input data/logt/difficulty.json --image_dir data/sa1b --output data/logt/captions.json
    python generate_traces.py chain --input data/logt/difficulty.json --captions data/logt/captions.json \\
        --image_dir data/sa1b --output data/logt/chains.json
    python generate_traces.py multi_turn --input data/logt/chains.json --image_dir data/sa1b --output data/logt/traces_multi_turn.json
    python generate_traces.py single_turn --input data/logt/difficulty.json --image_dir data/sa1b --output data/logt/traces_single_turn.json

Servers: VLM_BASE (GLM-4.5V) and, for the chain step, CHAIN_GENERATOR_BASE (gpt-oss-120b); see utils/llm.py.
"""

import argparse
import logging
import os
import random
from concurrent.futures import ThreadPoolExecutor

from PIL import Image

from prompts.traces import (
    CAPTION_PROMPT,
    CHAIN_SELECTION_PROMPT,
    GLM_TOOL_PROMPT,
    MULTI_HOP_CHAIN_PROMPT,
    MULTI_HOP_TRACE_PROMPT,
    MULTI_HOP_TURN_INSTRUCTION,
    SEARCH_CHAIN_PROMPT,
    SEARCH_TRACE_PROMPT,
    SEARCH_TURN_INSTRUCTION,
    SIMPLE_TRACE_PROMPT,
)
from utils.bbox import enlarge_bbox, iou, rel1000_to_pixel, replace_bboxes
from utils.glm import parse_tool_call, set_tool_call_bbox
from utils.image import (
    MIN_CROP_PIXELS,
    add_rulers,
    crop,
    draw_boxes,
    encode_image,
    load_image,
    resize,
)
from utils.llm import (
    build_messages,
    check_servers,
    get_client,
    image_message_part,
    strip_box_tokens,
)
from utils.runner import load_json, qa_key, run_tasks, setup_logging

logger = logging.getLogger(__name__)

MAX_TRIALS = 5  # attempts per task; a trace that breaks a rule is regenerated from scratch
MAX_TURNS = 10
ZOOM_ENLARGE = 1.1  # zoom_in boxes are enlarged by 10% before they are executed
SPATIAL_ANSWERS = ("left", "right", "above", "below")
# Fields of a question that every step copies to its output.
QA_FIELDS = ("image_id", "qid", "question", "answer", "question_type", "reference_bboxes", "image_size", "avg@8")


def qa_fields(task):
    return {k: task[k] for k in QA_FIELDS if k in task}


def prepare_image(task):
    """The resized image with the reference boxes drawn in red, and the crops of the reference boxes."""
    image = resize(load_image(task["image_dir"], task["image_id"]))
    assert list(image.size) == list(task["image_size"]), (
        f"image size {image.size} != {task['image_size']} from generate_qa.py"
    )
    w, h = image.size
    crops = [crop(image, bbox, min_pixels=w * h // 10) for bbox in task["reference_bboxes"]]
    return draw_boxes(image, task["reference_bboxes"]), crops


# ---------------------------------------------------------------------------------------------------------------
# caption


def generate_caption(task):
    image = Image.open(os.path.join(task["image_dir"], f"{task['image_id']}.jpg"))
    prompt = "Input image: <image>\n\nPlease generate a description for the input image."
    messages = build_messages(CAPTION_PROMPT, prompt, [encode_image(image)])
    caption, _ = get_client("vlm").chat(
        messages, temperature=0.8, top_p=0.95, seed=42, thinking=True, reasoning_fallback=True
    )
    return {"image_id": task["image_id"], "caption": strip_box_tokens(caption).strip()}


# ---------------------------------------------------------------------------------------------------------------
# chain


def extract_chain_body(raw_chain):
    """The chain after its "Chain:" header."""
    start = raw_chain.find("Chain:")
    if start == -1:
        start = raw_chain.find("**Chain:**")
    if start != -1:
        raw_chain = raw_chain[raw_chain.find("\n", start) + 1 :]
    return raw_chain


def generate_chain(task):
    question = task["question"]
    image, _ = prepare_image(task)
    chain_generator = get_client("chain_generator")
    vlm = get_client("vlm")

    multi_hop_messages = build_messages(
        MULTI_HOP_CHAIN_PROMPT, f"Please provide a logical chain for the following question.\n\nQuestion:\n{question}"
    )
    search_messages = build_messages(
        SEARCH_CHAIN_PROMPT,
        (
            "Please provide a logical chain describing how a human would perform an exhaustive visual search in the image to answer the following question.\n"
            "Use the caption only to infer the scene layout and guide the search plan — not to answer the question itself.\n\n"
            f"Caption:\n{task['caption']}\n\n"
            f"Question:\n{question}"
        ),
    )
    with ThreadPoolExecutor(max_workers=2) as executor:
        chains = list(
            executor.map(
                lambda messages: chain_generator.chat(messages, temperature=0.8, top_p=0.95, seed=42, thinking=True),
                (multi_hop_messages, search_messages),
            )
        )
    (multi_hop, multi_hop_reasoning), (search, search_reasoning) = chains
    multi_hop, search = extract_chain_body(multi_hop), extract_chain_body(search)

    # GLM-4.5V picks a chain twice, with the chains in either order.
    encoded = [encode_image(image)]
    selection_prompts = [
        "Please decide which chain is more appropriate for answering the question about this image.\n\n"
        f"Input image: <image>\nQuestion: {question}\n\n"
        f"Multi-hop chain:\n{multi_hop}\n\nExhaustive search chain:\n{search}",
        "Please decide which chain is more appropriate for answering the question about this image.\n\n"
        f"Input image: <image>\nQuestion:\n{question}\n\n"
        f"Exhaustive search chain:\n{search}\n\nMulti-hop chain:\n{multi_hop}",
    ]
    with ThreadPoolExecutor(max_workers=2) as executor:
        selections = list(
            executor.map(
                lambda prompt: vlm.chat(
                    build_messages(CHAIN_SELECTION_PROMPT, prompt, encoded),
                    temperature=0.6,
                    top_p=0.95,
                    thinking=True,
                    reasoning_fallback=True,
                ),
                selection_prompts,
            )
        )
    picks = [content.lower() if len(content) < 100 else "" for content, _ in selections]
    chain_type = "search" if all("search" in pick for pick in picks) else "multi_hop"
    logger.info(f"[{task['image_id']} {task['qid']}] chain: {chain_type}")

    return {
        **qa_fields(task),
        "chain": multi_hop if chain_type == "multi_hop" else search,
        "chain_type": chain_type,
        "chain_candidates": {
            "multi_hop": multi_hop,
            "multi_hop_reasoning": multi_hop_reasoning,
            "search": search,
            "search_reasoning": search_reasoning,
            "selection_reasoning": [reasoning for _, reasoning in selections],
        },
    }


# ---------------------------------------------------------------------------------------------------------------
# multi_turn


def zoom_in(image, bbox):
    """Execute a zoom_in call with a box normalized to [0, 1000]."""
    return crop(image, rel1000_to_pixel(bbox, image.size), min_pixels=MIN_CROP_PIXELS)


def check_zoom(raw_bbox, bbox, image_id, num_images, tool_calls):
    """Rules every zoom_in call must follow (raw_bbox as written, bbox enlarged); a failure regenerates the trace."""
    assert raw_bbox != [0, 0, 1000, 1000] and bbox != [0, 0, 1000, 1000], "zoom_in on the whole image"
    assert image_id < num_images, f"image_id {image_id} does not exist yet ({num_images} images)"
    bbox_w, bbox_h = raw_bbox[2] - raw_bbox[0], raw_bbox[3] - raw_bbox[1]
    assert bbox_w > 0 and bbox_h > 0, f"empty bbox {raw_bbox}"
    assert max(bbox_w, bbox_h) / min(bbox_w, bbox_h) <= 190, f"bbox too thin: {raw_bbox}"
    if tool_calls:
        last_bbox, last_image_id = tool_calls[-1]
        assert bbox != last_bbox, f"same bbox as the previous call: {bbox}"
        if image_id == last_image_id:
            assert iou(bbox, last_bbox) < 0.7, f"bbox overlaps the previous call too much: {bbox} vs {last_bbox}"


def generate_multi_turn(task, rng):
    """Returns (trace turns, final answer, tool calls [[bbox, image_id]], GLM thinking per turn, crops)."""
    image, ref_crops = prepare_image(task)
    chain, chain_type = task["chain"], task["chain_type"]
    vlm = get_client("vlm")
    w, h = image.size

    gen_input = f"Input image (image_id: 0): <image>\nInput image size: {w}x{h}\n"
    gen_input += "Cropped image that corresponds to the ground-truth region: <image>\n" * len(ref_crops)
    gen_input += f"\nQuestion:\n{task['question']}\nChain:\n{chain}"
    gen_input += (
        "\n\nPlease generate the reasoning trace based on the input above. "
        "In each turn, produce the reasoning trace for only **one step**. "
        "Plan your action in your internal thinking process within <thinking>...</thinking> tags, and output the reasoning trace for that step outside the thinking blocks. "
        "Do **not** mention the existence of the chain and red boxes explicitly in the output reasoning trace."
    )
    trace_prompt = MULTI_HOP_TRACE_PROMPT if chain_type == "multi_hop" else SEARCH_TRACE_PROMPT
    turn_instruction = MULTI_HOP_TURN_INSTRUCTION if chain_type == "multi_hop" else SEARCH_TURN_INSTRUCTION
    encoded = [encode_image(image)] + [encode_image(c) for c in ref_crops]
    messages = build_messages(GLM_TOOL_PROMPT, trace_prompt + "\n\n" + gen_input.strip(), encoded)
    steps = [line.strip() for line in chain.split("\n") if ")" in line]  # numbered chain steps, e.g. "1) ... (0)"

    images = [image]  # image_id -> image; zoom_in appends its crop
    rulers = {}
    trace, thinking, tool_calls = [], [], []
    answer = None
    for _ in range(MAX_TURNS):
        content, reasoning = vlm.chat(
            messages, temperature=0.8, top_p=0.95, seed=rng.randint(0, 1000000), thinking=True, reasoning_fallback=True
        )
        end = content.find("</tool_call>")
        if end != -1:
            content = content[: end + len("</tool_call>")]
            if list(parse_tool_call(content)) in tool_calls:
                continue  # exact repeat of an earlier call: sample this turn again
        content = content.replace("<|begin_of_box|>zoom_in", "<tool_call>zoom_in")

        assert "chain" not in content.lower(), content
        if "<tool_call>" in content:
            assert content.count("<tool_call>") == content.count("</tool_call>") == 1, content
        if "The question" in content:
            content = content[content.find("The question") :]
        if "</answer>" in content:
            content = content[: content.find("</answer>") + len("</answer>")]
        elif trace and content.startswith("The question"):
            content = content[content.find("\n") :].strip()  # only the final turn restates the question

        if "<tool_call>" not in content or "<answer>" in content:
            trace.append(content)
            thinking.append(reasoning or "")
            if "<answer>" in content:
                answer = content.split("<answer>")[1].split("</answer>")[0].strip()
            break

        raw_bbox, image_id = parse_tool_call(content)
        if raw_bbox is None:
            trace.append(content)
            thinking.append(reasoning or "")
            break
        bbox = enlarge_bbox([max(0, min(v, 1000)) for v in raw_bbox], (1000, 1000), ZOOM_ENLARGE)
        check_zoom(raw_bbox, bbox, image_id, len(images), tool_calls)
        if bbox != raw_bbox:
            # Write the enlarged box into the call and into every mention of the box in the text.
            content = replace_bboxes(set_tool_call_bbox(content, bbox), {tuple(raw_bbox): bbox}, coordinates=True)
            reasoning = replace_bboxes(reasoning or "", {tuple(raw_bbox): bbox}, coordinates=True)
        trace.append(content)
        thinking.append(reasoning or "")
        tool_calls.append([bbox, image_id])

        cropped = zoom_in(images[image_id], bbox)
        images.append(cropped)
        messages.append(
            {
                "role": "assistant",
                "reasoning": [{"type": "text", "text": reasoning or ""}],
                "content": [{"type": "text", "text": content}],
            }
        )
        tool_response = [
            {
                "type": "text",
                "text": f"<tool_response>\nimage_id: {len(images) - 1} (resized to {cropped.size[0]}x{cropped.size[1]})\n",
            },
            image_message_part(encode_image(cropped)),
            {"type": "text", "text": "\n</tool_response>\n\n"},
        ]
        next_step = len(tool_calls)
        if chain_type == "multi_hop" and next_step < len(steps):
            # Remind GLM-4.5V of the next chain step and show the image it names, with coordinate rulers.
            step = steps[next_step]
            step = step[step.find(")") + 1 :].strip()
            target = int(step[step.find("(") + 1 : step.find(")")].strip())
            tool_response.append(
                {
                    "type": "text",
                    "text": (
                        f'Recall that the next step in the chain is: "{step}", which specifies image_id {target}. '
                        + "\n\n"
                        + turn_instruction
                        + f"\n\nHere is the image_id {target}:\n"
                    ),
                }
            )
            if target not in rulers:
                target_image = images[target]
                rulers[target] = encode_image(
                    add_rulers(target_image, font_size=max(12, int(min(target_image.size) * 0.02)))
                )
            tool_response.append(image_message_part(rulers[target]))
        else:
            tool_response.append({"type": "text", "text": turn_instruction})
        messages.append({"role": "user", "content": tool_response})

    assert answer is not None, "no final answer"
    return trace, answer, tool_calls, thinking, images[1:]


def run_multi_turn(task):
    rng = random.Random(f"{task['seed']}-{task['image_id']}-{task['qid']}")
    trace, answer, tool_calls, thinking, crops = generate_multi_turn(task, rng)
    if task["debug_dir"]:
        for i, im in enumerate(crops, start=1):
            im.save(os.path.join(task["debug_dir"], f"{task['image_id']}_{task['qid']}_{i}.jpg"))
    return {
        **qa_fields(task),
        "chain": task["chain"],
        "chain_type": task["chain_type"],
        "reasoning_trace": trace,
        "prediction": answer,
        "tool_calls": tool_calls,
        "thinking_contents": thinking,
    }


# ---------------------------------------------------------------------------------------------------------------
# single_turn


def run_single_turn(task):
    rng = random.Random(f"{task['seed']}-{task['image_id']}-{task['qid']}")
    image, ref_crops = prepare_image(task)
    w, h = image.size
    gen_input = f"Input image (image_id: 0): <image>\nInput image size: {w}x{h}\n"
    gen_input += "Cropped image that corresponds to the ground-truth region: <image>\n" * len(ref_crops)
    gen_input += f"\nQuestion:\n{task['question']}"
    gen_input += (
        "\n\nPlease generate the reasoning trace based on the input above.\n\n"
        "IMPORTANT: 1) You must **not** mention the existence ofred boxes, cropped images, or ground-truth regions in the output reasoning trace."
    )
    if task["question_type"] == "perception_multi":
        if task["answer"] in SPATIAL_ANSWERS:
            gen_input += (
                "\n\n2) The question involves a spatial or relational comparison between two objects. "
                "You must use their bounding boxes to support your reasoning in the output reasoning trace."
            )
        else:
            gen_input += (
                "\n\n2) If the question involves a spatial or relational comparison between two objects, "
                "you must use their bounding boxes to support your reasoning in the output reasoning trace."
            )
    encoded = [encode_image(image)] + [encode_image(c) for c in ref_crops]
    trace, reasoning = get_client("vlm").chat(
        build_messages(SIMPLE_TRACE_PROMPT, gen_input, encoded),
        temperature=0.8,
        top_p=0.95,
        seed=rng.randint(0, 1000000),
        thinking=True,
        reasoning_fallback=True,
    )
    assert "<answer>" in trace and "</answer>" in trace, "no <answer> tags"
    if "[" in trace:  # boxes must be marked, so convert_traces.py can convert them to pixels
        assert "<|begin_of_box|>" in trace and "<|end_of_box|>" in trace, "box without <|begin_of_box|> tags"
    for word in ("crop", "ground-truth", "red box"):
        assert word not in trace.lower(), f"mentions {word!r}"
    assert "The question" in trace, "does not restate the question"
    return {
        **qa_fields(task),
        "chain": None,
        "chain_type": None,
        "reasoning_trace": trace,
        "prediction": trace.split("<answer>")[1].split("</answer>")[0].strip(),
        "tool_calls": None,
        "thinking_contents": [reasoning],
    }


# ---------------------------------------------------------------------------------------------------------------

STEPS = {
    "caption": generate_caption,
    "chain": generate_chain,
    "multi_turn": run_multi_turn,
    "single_turn": run_single_turn,
}


def worker(task):
    """Run the task's step, retrying up to MAX_TRIALS times; None if every attempt failed."""
    name = f"{task['image_id']}" + (f" {task['qid']}" if "qid" in task else "")
    for trial in range(MAX_TRIALS):
        try:
            return STEPS[task["step"]](task)
        except Exception as e:
            logger.warning(f"[{name}] {task['step']} attempt {trial + 1}/{MAX_TRIALS} failed: {e}")
    logger.error(f"[{name}] {task['step']} failed {MAX_TRIALS} times")
    return None


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("step", choices=list(STEPS), metavar="{" + ",".join(STEPS) + "}")
    parser.add_argument(
        "--input",
        nargs="+",
        required=True,
        help="avg_at_k.py judge output (caption, chain, single_turn) or chain output (multi_turn)",
    )
    parser.add_argument("--image_dir", required=True, help="SA-1B images")
    parser.add_argument("--output", required=True, help="output JSON; an existing file is resumed")
    parser.add_argument("--captions", nargs="+", help="caption output(s) (chain step only)")
    parser.add_argument(
        "--easy_threshold",
        type=float,
        default=1.0,
        help="questions with avg@8 >= this get a single-turn trace, the others a multi-turn trace",
    )
    parser.add_argument("--num_workers", type=int, default=16)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--debug_image_dir", default=None, help="multi_turn: save the zoom_in crops of each trace")
    args = parser.parse_args()
    setup_logging()

    questions = load_json(args.input)
    if args.step in ("caption", "chain"):
        questions = [q for q in questions if q["avg@8"] < args.easy_threshold]
    elif args.step == "single_turn":
        questions = [q for q in questions if q["avg@8"] >= args.easy_threshold]

    key = qa_key
    if args.step == "caption":
        questions = [{"image_id": image_id} for image_id in sorted({q["image_id"] for q in questions})]
        key = lambda x: x["image_id"]  # noqa: E731
    elif args.step == "chain":
        if not args.captions:
            parser.error("the chain step needs --captions")
        captions = {c["image_id"]: c["caption"] for c in load_json(args.captions)}
        missing = [q for q in questions if q["image_id"] not in captions]
        if missing:
            logger.warning(f"{len(missing)} questions have no caption and are skipped; run the caption step again")
        questions = [{**q, "caption": captions[q["image_id"]]} for q in questions if q["image_id"] in captions]
    if args.debug_image_dir:
        os.makedirs(args.debug_image_dir, exist_ok=True)

    tasks = [
        {**q, "step": args.step, "image_dir": args.image_dir, "seed": args.seed, "debug_dir": args.debug_image_dir}
        for q in questions
    ]
    check_servers(*(["vlm", "chain_generator"] if args.step == "chain" else ["vlm"]))
    run_tasks(worker, tasks, args.output, key=key, num_workers=args.num_workers, desc=args.step)


if __name__ == "__main__":
    main()
