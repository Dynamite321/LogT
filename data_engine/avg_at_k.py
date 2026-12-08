"""Stage 3: measure how hard each question is with avg@8.

avg@8 is the fraction of 8 answers, sampled from Qwen2.5-VL-7B-Instruct (no tools, temperature 0.8), that an LLM
judge finds consistent with the QA answer. It decides which trace a question gets in generate_traces.py:
questions with avg@8 = 1 get a single-turn trace without zoom-in, the others a chain-guided multi-turn trace.

Two passes; both resume from their output file:

    # 1. Sample 8 answers per question from the sampler at LLM_GENERATOR_BASE
    python avg_at_k.py sample --input data/logt/qa.json --image_dir data/sa1b --output data/logt/samples.json
    # 2. Judge them with the LLM judge at LLM_JUDGE_BASE; adds "avg@8" to every question
    python avg_at_k.py judge --input data/logt/samples.json --output data/logt/difficulty.json

A question whose requests fail is left out of the output and retried on the next run, so a server outage never
turns into a wrong avg@8. verl/logt_recipe/data_preprocess/avg_at_k.py computes the same score for the RL data.
"""

import argparse
import logging
import random

from prompts.difficulty import (
    ANSWER_JUDGE_PROMPT,
    SAMPLE_INPUT_PROMPT,
    SAMPLE_SYSTEM_PROMPT,
)
from utils.image import encode_image, load_image, resize
from utils.llm import build_messages, check_servers, get_client
from utils.runner import load_json, qa_key, run_tasks, setup_logging

logger = logging.getLogger(__name__)

NUM_SAMPLES = 8
SAMPLE_MIN_PIXELS = 512 * 28 * 28


def extract_boxed(text):
    if "\\boxed" in text:
        return text.split("\\boxed{")[1].split("}")[0]
    return text


def parse_judgement(content):
    """1.0 if the judge says the answers are consistent, else 0.0."""
    if "Judgement:" in content:
        return 1.0 if "1" in content.split("Judgement:")[-1].strip() else 0.0
    return 1.0 if content == "1" else 0.0


def sample(task):
    rng = random.Random(f"{task['seed']}-{task['image_id']}-{task['qid']}")
    try:
        image = resize(load_image(task["image_dir"], task["image_id"]), min_pixels=SAMPLE_MIN_PIXELS)
        messages = build_messages(
            SAMPLE_SYSTEM_PROMPT, SAMPLE_INPUT_PROMPT.format(question=task["question"]), [encode_image(image)]
        )
        client = get_client("sampler")
        predictions = []
        for _ in range(NUM_SAMPLES):
            content, _ = client.chat(messages, temperature=0.8, top_p=0.95, seed=rng.randint(0, 1000000))
            predictions.append(extract_boxed(content).replace("\\text{", ""))
    except Exception as e:
        logger.error(f"[{task['image_id']} {task['qid']}] sampling failed: {e}")
        return None
    result = {k: v for k, v in task.items() if k not in ("image_dir", "seed")}
    result["predictions"] = predictions
    return result


def judge(task):
    client = get_client("answer_judge")
    scores = []
    try:
        for prediction in task["predictions"]:
            prompt = ANSWER_JUDGE_PROMPT.format(
                question=task["question"], ground_truth=task["answer"], predict_str=prediction
            )
            content, _ = client.chat(build_messages(SAMPLE_SYSTEM_PROMPT, prompt), temperature=0.0, top_p=1.0)
            scores.append(parse_judgement(content))
    except Exception as e:
        logger.error(f"[{task['image_id']} {task['qid']}] judging failed: {e}")
        return None
    return {**task, "avg@8": sum(scores) / len(scores)}


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("pass_name", choices=["sample", "judge"], metavar="{sample,judge}")
    parser.add_argument(
        "--input", nargs="+", required=True, help="sample: collect_qa.py output; judge: sample output(s)"
    )
    parser.add_argument("--output", required=True, help="output JSON; an existing file is resumed")
    parser.add_argument("--image_dir", help="SA-1B images (sample pass only)")
    parser.add_argument("--num_workers", type=int, default=8)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()
    setup_logging()

    tasks = load_json(args.input)
    if args.pass_name == "sample":
        if not args.image_dir:
            parser.error("the sample pass needs --image_dir")
        tasks = [{**task, "image_dir": args.image_dir, "seed": args.seed} for task in tasks]
        check_servers("sampler")
        run_tasks(sample, tasks, args.output, key=qa_key, num_workers=args.num_workers, desc="Sampling")
    else:
        check_servers("answer_judge")
        results = run_tasks(judge, tasks, args.output, key=qa_key, num_workers=args.num_workers, desc="Judging")
        num_easy = sum(r["avg@8"] == 1 for r in results)
        logger.info(f"avg@8 = 1 for {num_easy} of {len(results)} questions")


if __name__ == "__main__":
    main()
