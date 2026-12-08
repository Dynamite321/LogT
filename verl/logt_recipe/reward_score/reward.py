import json
import ast
from typing import Union
from logt_recipe.reward_score.llm_judge import judge_acc
from verl.utils.reward_score.math_dapo import last_boxed_only_string, remove_boxed

try:
    from math_verify import parse, verify
except ImportError:
    print("To use Math-Verify, please install it first by running `pip install math-verify`.")


def normalize_answer(answer):
    if answer is None: return answer
    if "dfrac" in answer: answer = answer.replace("dfrac", "frac")
    if "text" in answer: answer = answer.replace("\\text", "")
    if "\\varnothing" in answer: answer = answer.replace("\\varnothing", "\\emptyset")
    if "minutes" in answer: answer = answer.replace("minutes", "")
    if "cm" in answer: answer = answer.replace("cm", "")
    return answer.strip()


def refactor_ground_truth(ground_truth):
    if isinstance(ground_truth, str) and "\\boxed{" not in ground_truth:
        return [str(ground_truth).strip()]

    refactored_ground_truth = []
    if isinstance(ground_truth, str):
        ground_truth = remove_boxed(last_boxed_only_string(ground_truth))
        ground_truth = ground_truth.strip()
        if ground_truth.startswith("["):
            ground_truth = ast.literal_eval(ground_truth)
            ground_truth = [str(g).strip() for g in ground_truth]
            refactored_ground_truth.extend(ground_truth)
        else:
            refactored_ground_truth.append(ground_truth)
    elif isinstance(ground_truth, list):
        for gt in ground_truth:
            gt = str(gt).strip()
            if "\\boxed{" in gt:
                gt = remove_boxed(last_boxed_only_string(gt))
            gt = gt.strip()
            if gt.startswith("["):
                gt = ast.literal_eval(gt)
                gt = [str(g).strip() for g in gt]
                refactored_ground_truth.extend(gt)
            else:
                refactored_ground_truth.append(gt)

    return refactored_ground_truth


def extract_answer(solution_str: str, use_answer_tag: bool = False):
    if use_answer_tag:
        answer_start_idx = solution_str.rfind("<answer>")
        if answer_start_idx == -1:
            return None
        answer_end_idx = solution_str.find("</answer>", answer_start_idx)
        if answer_end_idx == -1:
            answer_end_idx = solution_str.find("<|im_end|>", answer_start_idx)
        answer = solution_str[answer_start_idx + len("<answer>"): answer_end_idx].strip()
        return answer
    else:
        return last_boxed_only_string(solution_str)


def verify_format(solution_str: str, use_think_tag: bool = False, use_answer_tag: bool = False, strict: bool = True):
    """
    Verify the format of the solution.
    
    Args:
        solution_str: the solution string
        use_think_tag: whether to check for <think> tags
        use_answer_tag: whether to check for <answer> tags
        strict: whether to strictly check tool call format
    """
    solution_str = solution_str.lower()

    answer = extract_answer(solution_str, use_answer_tag)
    if answer is None:
        return False

    if use_think_tag:
        if not ("<think>" in solution_str and 
                solution_str.count("<think>") == solution_str.count("</think>")):
            return False

        if not (solution_str.count("<answer>") == solution_str.count("</answer>") == 1):
            return False

    # check the tool call format only if strict is True
    if strict and "<tool_call>" in solution_str:
        if not (
            solution_str.count("<tool_call>") == solution_str.count("</tool_call>") and
            solution_str.count("<tool_response>") == solution_str.count("</tool_response>")
        ):
            return False

        tool_call_start_idx = solution_str.find("<tool_call>")
        while tool_call_start_idx != -1:
            tool_call_end_idx = solution_str.find("</tool_call>", tool_call_start_idx)
            if tool_call_end_idx == -1:
                return False
            tool_call_content = solution_str[tool_call_start_idx + len("<tool_call>"): tool_call_end_idx]
            try:
                tool_call_content = json.loads(tool_call_content)
                assert tool_call_content["name"] == "zoom_in"
                assert tool_call_content["arguments"]["bbox_2d"] is not None
                assert isinstance(tool_call_content["arguments"]["bbox_2d"], list)
                assert len(tool_call_content["arguments"]["bbox_2d"]) == 4
                assert all(isinstance(x, (int, float)) for x in tool_call_content["arguments"]["bbox_2d"])
                assert tool_call_content["arguments"]["image_id"] is not None
                assert isinstance(tool_call_content["arguments"]["image_id"], int)
            except:
                return False

            tool_call_start_idx = solution_str.find("<tool_call>", tool_call_end_idx)

    return True


def verify_solution(solution_str: str, ground_truth: Union[str, list[str]], question: str = None, use_judge: bool = False, use_answer_tag: bool = False):
    answer = extract_answer(solution_str, use_answer_tag)
    if answer is None:
        return False

    # check if the answer is correct
    try:
        if use_judge:
            if "\\boxed{" in answer:
                answer = remove_boxed(answer)
            if "\\boxed{" in ground_truth[0]:
                ground_truth[0] = remove_boxed(ground_truth[0])
            if isinstance(ground_truth[0], list):
                ground_truth[0] = ground_truth[0][0]

            return judge_acc(question, answer, ground_truth[0])
        else:
            if not "\\boxed{" in answer:
                answer = "\\boxed{" + answer + "}"
            ground_truth = refactor_ground_truth(ground_truth)

            for gt in ground_truth:
                if not "\\boxed{" in gt:
                    gt = "\\boxed{" + gt + "}"

                parsed_gt = parse(normalize_answer(gt.lower()), parsing_timeout=None)
                parsed_answer = parse(normalize_answer(answer.lower()), parsing_timeout=None)

                if verify(parsed_answer, parsed_gt, timeout_seconds=None):
                    return True
    except:
        return False

    return False


def compute_score(
    data_source: str,
    solution_str: str,
    ground_truth: Union[str, list[str]],
    acc_score: float = 1.0,
    format_score: float = 0.5,
    extra_info=None,
    **kwargs,
):
    """
    The LogT reward (custom_reward_function.name in logt_grpo.yaml).

    Args:
        solution_str: the solution text
        ground_truth: the ground truth
        acc_score: the score for the correct answer
        format_score: the score for the correct format

    The final reward is computed as: 
        reward = acc_reward + format_reward
    """
    solution_str = solution_str.replace("<think>\nyour step-by-step reasoning\n</think>", "")
    solution_str = solution_str.replace("<answer>\nyour final answer\n</answer>", "")
    solution_str = solution_str.replace("<tool_call>\nyour function call\n</tool_call>", "")
    solution_str = solution_str.replace("<think>...</think>", "")
    solution_str = solution_str.replace("<answer>...</answer>", "")
    solution_str = solution_str.replace("<tool_call>...</tool_call>", "")

    acc_correct = verify_solution(
        solution_str,
        ground_truth,
        question=extra_info.get("question", None),
        use_judge=extra_info.get("use_judge", False),
        use_answer_tag=extra_info.get("use_answer_tag", False),
    )
    format_correct = verify_format(
        solution_str,
        use_think_tag=extra_info.get("use_think_tag", False),
        use_answer_tag=extra_info.get("use_answer_tag", False),
    )
    acc_reward = acc_score if acc_correct else 0.0
    format_reward = format_score if format_correct else 0.0
    reward = acc_reward + format_reward
    # print(f"solution_str: {solution_str}\nground_truth: {ground_truth}\nacc_correct: {acc_correct}\nformat_correct: {format_correct}\nreward: {reward}\n" + "-"*100 + "\n\n")

    return {
        "score": reward,
        "acc": acc_reward,
        "format": format_reward,
    }


if __name__ == "__main__":
    print("=" * 80)
    print("Test: tool_call format (zoom_in)")
    print("=" * 80)
    solution_str = "<tool_call>\n{\"name\": \"zoom_in\", \"arguments\": {\"bbox_2d\": [105, 342, 125, 358], \"image_id\": 0}}\n</tool_call>user\n<tool_response>\nHere is the image cropped from the original image using `bbox_2d: [105, 342, 125, 358]`.\n</tool_response>\nassistant\nThe car in the image is black. Therefore, the answer is (B) black. \\boxed{B}"
    ground_truth = ["(B) black", "B", "black", "B. black"]
    extra_info = {
        "question": "What is the color of the car?",
    }
    score = compute_score("common_reasoning", solution_str, ground_truth, extra_info=extra_info)
    print(f"Score: {score}")
