"""Stage 6: rewrite the final turn of traces that do not restate the question.

GLM-4.5V rewrites the final turn so that it restates the question and, for questions that compare two objects
(left / right / above / below), cites the boxes of both objects from earlier turns. The answer must not change.
Traces whose final turn already contains "The question" are kept as they are, and so is a trace whose final
turn could not be rewritten in 5 attempts.

    python refine_traces.py --input data/logt/traces_converted.json --output data/logt/traces_refined.json

Server: VLM_BASE (GLM-4.5V), see utils/llm.py.
"""

import argparse
import logging
import random

from prompts.refine import REFINE_LAST_TURN_PROMPT
from utils.llm import build_messages, check_servers, get_client, strip_box_tokens
from utils.runner import load_json, qa_key, run_tasks, setup_logging

logger = logging.getLogger(__name__)

MAX_TRIALS = 5
SPATIAL_ANSWERS = ("left", "right", "above", "below")


def build_prompt(question, question_type, turns):
    prompt = f"Please help me refine the last turn of the following reasoning trace.\n\nQuestion:\n{question}\n\nReasoning trace:\n"
    answer = None
    for i, turn in enumerate(turns):
        thinking = turn.split("<think>")[1].split("</think>")[0].strip() if "<think>" in turn else ""
        if "<answer>" in turn:
            answer = turn.split("<answer>")[1].split("</answer>")[0].strip()
            prompt += f"Turn {i + 1}:\n{thinking}\n<answer>{answer}</answer>\n\n"
        else:
            prompt += f"Turn {i + 1}:\n{thinking}\n\n"
    if question_type == "perception_multi":
        if answer in SPATIAL_ANSWERS:
            prompt += (
                "IMPORTANT: The question involves a spatial or relational comparison between two objects. "
                "You should insert a sentence in the final turn that naturally compares them using their bounding boxes. "
                "Your output MUST **cite the exact coordinates** in the final turn **exactly as they appear in the reasoning trace**."
            )
        else:
            prompt += (
                "IMPORTANT: If the question involves a spatial or relational comparison between two objects, "
                "insert a sentence in the final turn that naturally compares them using their bounding boxes, "
                "and your output MUST **cite the exact coordinates** in the final turn **exactly as they appear in the reasoning trace**."
            )
    return prompt.strip(), answer


def refine_last_turn(task, rng):
    prompt, answer = build_prompt(task["question"], task["question_type"], task["sft_trace"])
    content, _ = get_client("vlm").chat(
        build_messages(REFINE_LAST_TURN_PROMPT, prompt),
        temperature=0.8,
        top_p=0.95,
        seed=rng.randint(0, 1000000),
        thinking=True,
    )
    assert "<answer>" in content and "</answer>" in content, "no <answer> tags"
    assert "The question" in content, "does not restate the question"
    content = strip_box_tokens(content).strip()
    thinking = content.split("<answer>")[0].strip()
    new_answer = content.split("<answer>")[1].split("</answer>")[0].strip()
    assert new_answer == answer, f"answer changed: {answer!r} -> {new_answer!r}"
    final_turn = f"<think>\n{thinking}\n</think>\n<answer>\n{new_answer}\n</answer>"
    if task["question_type"] == "perception_multi" and task["answer"] in SPATIAL_ANSWERS:
        assert "[" in final_turn and "]" in final_turn, "no box coordinates"
    return final_turn


def refine(task):
    result = {k: v for k, v in task.items() if k != "seed"}
    if "The question" in task["sft_trace"][-1]:
        return result
    rng = random.Random(f"{task['seed']}-{task['image_id']}-{task['qid']}")
    for trial in range(MAX_TRIALS):
        try:
            result["sft_trace"] = task["sft_trace"][:-1] + [refine_last_turn(task, rng)]
            break
        except Exception as e:
            logger.warning(f"[{task['image_id']} {task['qid']}] attempt {trial + 1}/{MAX_TRIALS} failed: {e}")
    else:
        logger.error(f"[{task['image_id']} {task['qid']}] could not refine the final turn; keeping it unchanged")
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--input", nargs="+", required=True, help="convert_traces.py output")
    parser.add_argument("--output", required=True, help="output JSON; an existing file is resumed")
    parser.add_argument("--num_workers", type=int, default=4)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()
    setup_logging()

    tasks = [{**task, "seed": args.seed} for task in load_json(args.input)]
    check_servers("vlm")
    run_tasks(refine, tasks, args.output, key=qa_key, num_workers=args.num_workers, desc="Refining")


if __name__ == "__main__":
    main()
