"""Stage 7: build the SFT data.

Each trace becomes a conversation with the prompts of eval/logt_vllm_inference.py: the system prompt with the
zoom_in tool, the question with the output-format instructions, and one assistant message per turn. After each
zoom_in call, a user message returns the crop. The crops are made again from the clean image (GLM-4.5V saw red
boxes on it) and saved to <image_out_dir>/<image_id>_<qid>/<i>.jpg. "images" lists these paths, relative to
image_out_dir, in the order of the <image> placeholders.

Questions on images of V* Bench (which also come from SA-1B) are left out.

    python build_sft.py --input data/logt/traces_refined.json --image_dir data/sa1b --vstar_dir ../verl/data/vstar_bench \\
        --output data/logt/sft.json --image_out_dir data/logt/sft_images
"""

import argparse
import json
import logging
import os

from tqdm import tqdm

from prompts.sft import INPUT_PROMPT, SYSTEM_PROMPT, USER_PROMPT_1, USER_PROMPT_2
from utils.image import MIN_CROP_PIXELS, crop, load_image, resize
from utils.runner import load_json, save_json, setup_logging

logger = logging.getLogger(__name__)


def vstar_image_ids(vstar_dir):
    with open(os.path.join(vstar_dir, "test_questions.jsonl")) as f:
        return {os.path.splitext(os.path.basename(json.loads(line)["image"]))[0] for line in f if line.strip()}


def build_conversation(entry, image):
    """(messages, images) for one trace; images[0] is the input image, images[k] the crop of the k-th zoom_in call."""
    w, h = image.size
    messages = [
        {"role": "system", "content": SYSTEM_PROMPT},
        {"role": "user", "content": INPUT_PROMPT.format(w=w, h=h, question=entry["question"]) + "\n\n" + USER_PROMPT_1},
    ]
    images = [image]
    min_pixels = max(MIN_CROP_PIXELS, w * h // 10)
    for turn in entry["sft_trace"]:
        messages.append({"role": "assistant", "content": turn})
        if "<tool_call>" in turn:
            call = json.loads(turn.split("<tool_call>")[1].split("</tool_call>")[0])
            cropped = crop(images[call["arguments"]["image_id"]], call["arguments"]["bbox_2d"], min_pixels=min_pixels)
            images.append(cropped)
            messages.append(
                {
                    "role": "user",
                    "content": (
                        f"<tool_response>\nimage_id {len(images) - 1} (resized to {cropped.size[0]}x{cropped.size[1]}): <image>\n"
                        "</tool_response>\n\n" + USER_PROMPT_2
                    ),
                }
            )
    return messages, images


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--input", nargs="+", required=True, help="refine_traces.py output")
    parser.add_argument("--image_dir", required=True, help="SA-1B images")
    parser.add_argument(
        "--vstar_dir", required=True, help="V* Bench folder with test_questions.jsonl (craigwu/vstar_bench)"
    )
    parser.add_argument("--output", required=True, help="SFT JSON")
    parser.add_argument("--image_out_dir", required=True, help="folder for the SFT images")
    args = parser.parse_args()
    setup_logging()

    excluded = vstar_image_ids(args.vstar_dir)
    data = load_json(args.input)
    output = []
    num_excluded = 0
    for entry in tqdm(data, desc="Building SFT data"):
        if entry["image_id"] in excluded:
            num_excluded += 1
            continue
        name = f"{entry['image_id']}_{entry['qid']}"
        try:
            image = resize(load_image(args.image_dir, entry["image_id"]), min_pixels=MIN_CROP_PIXELS)
            messages, images = build_conversation(entry, image)
        except Exception as e:
            logger.warning(f"[{name}] skipped: {e}")
            continue
        os.makedirs(os.path.join(args.image_out_dir, name), exist_ok=True)
        paths = []
        for i, im in enumerate(images):
            im.save(os.path.join(args.image_out_dir, name, f"{i}.jpg"))
            paths.append(f"{name}/{i}.jpg")
        output.append({"messages": messages, "images": paths})

    save_json(args.output, output)
    logger.info(f"Saved {len(output)} conversations to {args.output} ({num_excluded} on V* Bench images left out)")


if __name__ == "__main__":
    main()
