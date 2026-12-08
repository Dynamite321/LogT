"""
Compute avg@8 for the VisualProbe and DeepEyes training questions and write {output_dir}/judge.json.

avg@8 is the fraction of 8 sampled answers that an LLM judge marks correct. visual_probe_train_w_tool.py
and deepeyes_w_tool.py read {local_dir}/judge.json and drop questions with avg@8 == 1 (always solved).

Adapted from data_engine/avg_at_k.py, which runs on the SA-1B synthetic data. Changes:
- Reads {local_dir}/train.json (doc_id / problem / solution / images) directly and loads each image from
  the path in `images`, the same way the preprocessors do.
- Writes image_id / qid in the form each preprocessor looks up:
    visual_probe: image_id = qid = doc_id
    deepeyes:     image_id = image file name without extension, qid = doc_id
- Uses the same question and ground truth as the preprocessors, so the judge sees what the RL reward sees.
- Stops if the server needed by the current pass cannot be reached (otherwise every answer would be empty,
  every avg@8 would be 0, and the filter would silently keep everything).

Two passes, each against an OpenAI-compatible server (e.g. vLLM):
    # 1. Sample 8 answers per question from Qwen2.5-VL-7B-Instruct (the generator used in the paper)
    #    served at $LLM_GENERATOR_BASE -> {output_dir}/sample.json
    python logt_recipe/data_preprocess/avg_at_k.py --dataset visual_probe --task_type sample
    # 2. Judge each answer with the model at $LLM_JUDGE_BASE -> {output_dir}/judge.json
    python logt_recipe/data_preprocess/avg_at_k.py --dataset visual_probe --task_type judge

{output_dir} defaults to --local_dir, where the preprocessors read judge.json. Each pass resumes from its
existing output file, so an existing judge.json there counts as finished work: pass another --output_dir
to keep it.
"""

import argparse
import json
import logging
import multiprocessing
import os
import random
import re
import sys

import datasets
import requests
from openai import OpenAI
from PIL import Image
from qwen_vl_utils import smart_resize
from tqdm import tqdm

from verl.tools.utils.zoom_in_utils import encode_image_to_base64

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from deepeyes_w_tool import extract_choice_content_deepeyes  # noqa: E402  (same ground truth as the preprocessor)

multiprocessing.set_start_method('fork', force=True)
logging.basicConfig(
    level=logging.WARNING,
    format='%(levelname)s - %(message)s',
    datefmt='%H:%M:%S'
)
logger = logging.getLogger(__name__)


DEFAULT_LOCAL_DIRS = {
    "visual_probe": "data/VisualProbe_train",
    "deepeyes": "data/DeepEyes_train_4K",
}

NUM_SAMPLES = 8
# avg@8 in the paper is measured with Qwen2.5-VL-7B-Instruct. --generator_model overrides it.
DEFAULT_GENERATOR_MODEL = "Qwen/Qwen2.5-VL-7B-Instruct"

openai_api_key = "EMPTY"
openai_api_base_generator = os.environ.get("LLM_GENERATOR_BASE", "http://0.0.0.0:18904/v1")
openai_api_base_judge = os.environ.get("LLM_JUDGE_BASE", "http://0.0.0.0:18901/v1")

client_generator = None
client_judge = None
model_name_generator = ""
model_name_judge = ""

SYSTEM_PROMPT = """You are a helpful assistant."""

INPUT_PROMPT = """<image>{question}

Please reason step by step. The final answer **MUST** be put in \\boxed{{}}."""


JUDGE_PROMPT = """Below are two answers to a question. Question is [Question], [Standard Answer] is the standard answer to the question, and [Model_answer] is the answer extracted from a model's output to this question. Determine whether these two answers are consistent.
Note that [Model Answer] is consistent with [Standard Answer] whenever they are essentially the same. If the meaning is expressed in the same way, it is considered consistent, for example, 'pink' and 'it is pink'.
If they are consistent, Judement is 1; if they are different, Judement is 0. Just output Judement and don't output anything else.

[Question]: Is the countertop tan or blue?
[Standard Answer]: (A) The countertop is tan.
[Model_answer]: tan
Judgement: 1

[Question]: On which side of the picture is the barrier?
[Standard Answer]: B. The barrier is on the left side of the picture.
[Model_answer]: B
Judgement: 1

[Question]: Is the kite brown and large?
[Standard Answer]: (A) Yes, the kite is brown and large.
[Model_answer]: Yes
Judgement: 1

[Question]: Are the spots on a giraffe?
[Standard Answer]: C. No, the spots are on a banana.
[Model_answer]: no
Judgement: 1

[Question]: Who is wearing pants?
[Standard Answer]: (D) The boy is wearing pants.
[Model_answer]: (D) The girl in the picture is wearing pants.
Judgement: 0

[Question]: Is the man phone both blue and closed?
[Standard Answer]: (B) Yes, the man phone is both blue and closed.
[Model_answer]: No.
Judgement: 0

[Question]: What color is the towel in the center of the picture?
[Standard Answer]: (A) The towel in the center of the picture is blue.
[Model_answer]: The towel in the center of the picture is pink.
Judgement: 0

[Question]: {question}
[Standard Answer]: {ground_truth}
[Model_answer]: {predict_str}
Judgement:"""


def list_models(api_base):
    """Return the ids of the models served at api_base, or [] if it cannot be reached."""
    try:
        response = requests.get(f"{api_base}/models", timeout=5)
        response.raise_for_status()
        return [m["id"] for m in response.json().get("data", [])]
    except Exception as e:
        logger.warning(f"Failed to get model from {api_base}: {e}")
    return []


def discover_model(api_base):
    """Return the first model served at api_base, or "" if it cannot be reached."""
    models = list_models(api_base)
    return models[0] if models else ""


def find_served_model(served, wanted):
    """Return the served id for `wanted`: an exact match, else one with the same last path component
    (e.g. a local copy served as /models/Qwen2.5-VL-7B-Instruct). Return "" if none matches."""
    if wanted in served:
        return wanted
    name = wanted.rstrip("/").split("/")[-1]
    matches = [m for m in served if m.rstrip("/").split("/")[-1] == name]
    return matches[0] if len(matches) == 1 else ""


def initialize_clients(task_type, generator_model=DEFAULT_GENERATOR_MODEL):
    """Initialize clients and discover models once globally (before the worker processes fork)."""
    global client_generator, client_judge, model_name_generator, model_name_judge

    client_generator = OpenAI(api_key=openai_api_key, base_url=openai_api_base_generator, timeout=300.0)
    client_judge = OpenAI(api_key=openai_api_key, base_url=openai_api_base_judge, timeout=300.0)

    if task_type == "sample":
        served = list_models(openai_api_base_generator)
        if not served:
            raise SystemExit(f"No generator model reachable at {openai_api_base_generator} (set LLM_GENERATOR_BASE).")
        model_name_generator = find_served_model(served, generator_model)
        if not model_name_generator:
            raise SystemExit(
                f"{openai_api_base_generator} serves {served}, not {generator_model}. Serve {generator_model} "
                f"(the generator used in the paper), or pass --generator_model to sample from another model."
            )
        logger.warning(f"✓ Generator model: {model_name_generator}")
    else:
        model_name_judge = discover_model(openai_api_base_judge)
        if not model_name_judge:
            raise SystemExit(f"No judge model reachable at {openai_api_base_judge} (set LLM_JUDGE_BASE).")
        logger.warning(f"✓ Judge model discovered: {model_name_judge}")


def init_worker():
    """Initializer for worker processes to set deterministic RNG seeds."""
    random.seed(42)


def extract_answer(text):
    if '\\boxed' in text:
        text = text.split('\\boxed{')[1].split('}')[0]
        return text
    return text


def build_messages(system_prompt, prompt, images=[]):
    """
    Build messages in OpenAI API format with base64-encoded images.

    Parameters:
        system_prompt (str): System prompt text
        prompt (str): User prompt text (may contain <image> placeholders)
        images (list): List of PIL.Image objects to be embedded

    Returns:
        list: Formatted messages for OpenAI API
    """
    if len(images) == 0:
        return [
            {"role": "system", "content": [{"type": "text", "text": system_prompt}]},
            {"role": "user", "content": [{"type": "text", "text": prompt}]}
        ]

    content_list = []
    segments = re.split("(<image>)", prompt)
    segments = [item for item in segments if item != ""]
    img_idx = 0
    for segment in segments:
        if segment == "<image>":
            if img_idx < len(images):
                content_list.append(
                    {
                        "type": "image_url",
                        "image_url": {"url": f"data:image/jpeg;base64,{encode_image_to_base64(images[img_idx])}"}
                    }
                )
                img_idx += 1
        else:
            content_list.append(
                {
                    "type": "text",
                    "text": segment
                }
            )

    return [
        {"role": "system", "content": [{"type": "text", "text": system_prompt}]},
        {"role": "user", "content": content_list}
    ]


def generate_response(client, model_name, messages, temperature, seed=None):
    response = client.chat.completions.create(
        model=model_name,
        messages=messages,
        temperature=temperature,
        top_p=0.95 if temperature > 0.0 else 1.0,
        timeout=300.0,
        seed=seed,
    )

    message = response.choices[0].message
    reasoning_content = getattr(message, "reasoning_content", "") or ""
    if isinstance(reasoning_content, list):
        reasoning_content = "".join(
            item.get("text", "") if isinstance(item, dict) else str(item)
            for item in reasoning_content
        )
    reasoning_content = str(reasoning_content).strip()

    content = getattr(message, "content", "") or ""
    if isinstance(content, list):
        # Some SDK/model combinations may return structured content parts.
        content = "".join(
            item.get("text", "") if isinstance(item, dict) else str(item)
            for item in content
        )
    content = str(content).strip()
    return content, reasoning_content


def load_tasks(dataset_name, local_dir):
    """One task per question, with the IDs, question and ground truth that the dataset's preprocessor uses."""
    dataset = datasets.load_dataset("json", data_files=f"{local_dir}/train.json", split="train")

    tasks = []
    for example in dataset:
        doc_id = example["doc_id"]
        image_rel_path = example["images"][0]
        question = example["problem"].replace("<image>", "").strip()
        answer = example["solution"].strip()

        if dataset_name == "visual_probe":
            # visual_probe_train_w_tool.py looks up doc_id in image_id
            image_id = doc_id
            ground_truth = answer
        else:
            # deepeyes_w_tool.py looks up (image file name without extension, doc_id)
            image_id = image_rel_path.split("/")[-1].split(".")[0]
            ground_truth = answer
            if len(answer) == 1 and answer in ["A", "B", "C", "D"] and "A." in question:
                if "\nA." not in question:
                    question = question.replace("A.", "\nA.")
                choice_content = extract_choice_content_deepeyes(question, answer)
                if choice_content:
                    ground_truth = f"{answer}. {choice_content}"

        tasks.append({
            "image_id": image_id,
            "qid": doc_id,
            "question": question,
            "answer": ground_truth,
            "image_path": os.path.join(os.path.dirname(local_dir), image_rel_path),
        })

    num_keys = len({(task["image_id"], task["qid"]) for task in tasks})
    if num_keys != len(tasks):
        logger.warning(f"{len(tasks) - num_keys} questions share an (image_id, qid) with another one; "
                       f"the preprocessor keeps only one avg@8 per key.")
    return tasks


def process_generate_task(task):
    image_id = task["image_id"]
    qid = task["qid"]
    question = task["question"]
    answer = task["answer"]
    task_type = task.pop("task_type")

    if task_type == "sample":
        image = Image.open(task["image_path"])
        w, h = image.size
        new_h, new_w = smart_resize(h, w, factor=28, min_pixels=512*28*28, max_pixels=8192*28*28)
        if new_h != h or new_w != w:
            image = image.resize((new_w, new_h), Image.Resampling.LANCZOS)

        prompt = INPUT_PROMPT.format(question=question)
        messages = build_messages(SYSTEM_PROMPT, prompt, [image])
        predictions = []
        for _ in range(NUM_SAMPLES):
            try:
                content, reasoning_content = generate_response(
                    client_generator,
                    model_name_generator,
                    messages,
                    temperature=0.8,
                    seed=random.randint(0, 1000000),
                )
                predictions.append(extract_answer(content).replace("\\text{", ""))
            except Exception as e:
                predictions.append("")
                logger.warning(f"Error generating response for {image_id} / {qid}: {e}")

        return {
            "image_id": image_id,
            "qid": qid,
            "question": question,
            "answer": answer,
            "image_path": task["image_path"],
            "predictions": predictions
        }
    elif task_type == "judge":
        predictions = task["predictions"]
        acc_rewards = []
        for pred in predictions:
            prompt = JUDGE_PROMPT.format(question=question, ground_truth=answer, predict_str=pred)
            messages = build_messages(SYSTEM_PROMPT, prompt)
            try:
                content, reasoning_content = generate_response(
                    client_judge,
                    model_name_judge,
                    messages,
                    temperature=0.0,
                )
            except Exception as e:
                acc_rewards.append(0.0)
                logger.warning(f"Error generating response for prompt {prompt}: {e}")
                continue
            if 'Judgement:' in content:
                content = content.split('Judgement:')[-1].strip()
                if '1' in content:
                    acc_rewards.append(1.0)
                elif '0' in content:
                    acc_rewards.append(0.0)
                else:
                    acc_rewards.append(0.0)
            else:
                if content == '1':
                    acc_rewards.append(1.0)
                elif content == '0':
                    acc_rewards.append(0.0)
                else:
                    acc_rewards.append(0.0)

        return {
            "image_id": image_id,
            "qid": qid,
            "question": question,
            "answer": answer,
            "predictions": predictions,
            f"avg@{NUM_SAMPLES}": sum(acc_rewards) / len(acc_rewards)
        }
    else:
        raise ValueError(f"Invalid task type: {task_type}")


def main(args):
    initialize_clients(args.task_type, args.generator_model)
    os.makedirs(args.output_dir, exist_ok=True)
    output_path = os.path.join(args.output_dir, f"{args.task_type}.json")

    if os.path.exists(output_path):
        with open(output_path, "r") as f:
            existing_outputs = json.load(f)
    else:
        existing_outputs = []
    finished_tasks = set([(task["image_id"], task["qid"]) for task in existing_outputs])

    if args.task_type == "sample":
        tasks = load_tasks(args.dataset, args.local_dir)
    else:
        with open(os.path.join(args.output_dir, "sample.json"), "r") as f:
            tasks = json.load(f)

    tasks = [task for task in tasks if (task["image_id"], task["qid"]) not in finished_tasks]
    tasks = sorted(tasks, key=lambda x: (x["image_id"], x["qid"]))
    logger.warning(f"{len(tasks)} tasks to run, {len(finished_tasks)} already in {output_path}")

    for task in tasks:
        task["task_type"] = args.task_type

    output_data = existing_outputs
    optimal_workers = min(args.num_workers, multiprocessing.cpu_count())
    logger.warning(f"Using {optimal_workers} workers with fork method (instant startup)")

    with multiprocessing.Pool(processes=optimal_workers, initializer=init_worker) as pool:
        with tqdm(total=len(tasks), desc=f"{args.task_type} ({args.dataset})") as pbar:
            for result in pool.imap_unordered(process_generate_task, tasks, chunksize=1):
                if result is not None:
                    output_data.append(result)
                pbar.update(1)

                if len(output_data) % 50 == 0:
                    with open(output_path, "w") as f:
                        json.dump(output_data, f, indent=2)

    output_data = sorted(output_data, key=lambda x: (x["image_id"], x["qid"]))
    with open(output_path, "w") as f:
        json.dump(output_data, f, indent=2)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--dataset", required=True, choices=list(DEFAULT_LOCAL_DIRS))
    parser.add_argument("--task_type", required=True, choices=["sample", "judge"])
    parser.add_argument("--local_dir", default=None, help="Dataset folder containing train.json (default: per dataset).")
    parser.add_argument("--output_dir", default=None, help="Where sample.json / judge.json go (default: --local_dir).")
    parser.add_argument("--num_workers", type=int, default=8)
    parser.add_argument(
        "--generator_model",
        default=DEFAULT_GENERATOR_MODEL,
        help="Model that answers the questions in the sample pass; it must be served at $LLM_GENERATOR_BASE "
        "(default: %(default)s, as in the paper).",
    )
    args = parser.parse_args()
    args.local_dir = args.local_dir or DEFAULT_LOCAL_DIRS[args.dataset]
    args.output_dir = args.output_dir or args.local_dir
    main(args)
