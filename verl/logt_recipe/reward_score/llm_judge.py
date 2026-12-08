import os
import re
import random
import requests
import logging

from openai import OpenAI

logger = logging.getLogger(__name__)
logger.setLevel(os.getenv("VERL_LOGGING_LEVEL", "WARN"))

openai_api_key = "EMPTY"
openai_api_base = os.environ.get("LLM_JUDGE_BASE", "http://0.0.0.0:18901/v1")

client = OpenAI(
    api_key=openai_api_key,
    base_url=openai_api_base,
)

model_name = ""
if openai_api_base:
    try:
        response = requests.get(f"{openai_api_base}/models")
        response.raise_for_status()
        models = response.json()
        if models.get("data"):
            model_name = models["data"][0]["id"]
        else:
            logger.warning("No models found at the specified API base for reward scoring.")
    except (requests.exceptions.RequestException, KeyError, IndexError) as e:
        logger.warning(f"Failed to get model from {openai_api_base}: {e}. Reward scoring will be disabled.")


def get_chat_template():
    chat_template = """Below are two answers to a question. Question is [Question], [Standard Answer] is the standard answer to the question, and [Model_answer] is the answer extracted from a model's output to this question.  Determine whether these two answers are consistent.
Note that [Model Answer] is consistent with [Standard Answer] whenever they are essentially the same. If the meaning is expressed in the same way, it is considered consistent, for example, "pink" and "it is pink".
If they are consistent, Judement is "CORRECT"; if they are different, Judement is "INCORRECT". Just output Judement and don't output anything else.\n\n"""
    return chat_template


def get_gpt4_score_ICE():
    example_1 = """[Question]: Is the countertop tan or blue?
[Standard Answer]: B. The countertop is tan.
[Model_answer]: tan
Judgement: CORRECT"""

    example_2 = """[Question]: On which side of the picture is the barrier?
[Standard Answer]: A. The barrier is on the left side of the picture.
[Model_answer]: A
Judgement: CORRECT"""

    example_3 = """[Question]: Is the kite brown and large?
[Standard Answer]: B. Yes, the kite is brown and large.
[Model_answer]: Yes
Judgement: CORRECT"""

    example_4 = """[Question]: Are the spots on a giraffe?
[Standard Answer]: A. No, the spots are on a banana.
[Model_answer]: no
Judgement: CORRECT"""

    example_5 = """[Question]: Who is wearing pants?
[Standard Answer]: B. The boy is wearing pants.
[Model_answer] : C. The girl in the picture is wearing pants.
Judgement: INCORRECT"""

    example_6 = """[Question]: Is the man phone both blue and closed?
[Standard Answer]: A. Yes, the man phone is both blue and closed.
[Model_answer] : No.
Judgement: INCORRECT"""

    example_7 = """[Question]: What color is the towel in the center of the picture?
[Standard Answer]: D. The towel in the center of the picture is blue.
[Model_answer] : The towel in the center of the picture is pink.
Judgement: INCORRECT"""

    return [example_1, example_2, example_3, example_4, example_5, example_6, example_7]


def get_acc_prompt(predict_str, ground_truth, question):
    examples = get_gpt4_score_ICE()
    chat_template = get_chat_template()
    demo_prompt = chat_template
    for example in examples:
        demo_prompt += example + '\n\n'
    test_prompt = f"""[Question]: {question}
[Standard Answer]: {ground_truth}
[Model_answer]: {predict_str}
Judgement:"""
    full_prompt = f'{demo_prompt}{test_prompt}'

    return full_prompt


def judge_acc(question, answer, ground_truth):
    if len(answer) > 1000:
        # Penalize excessively long answers (potential judge hacking)
        return False
    
    if not client or not model_name:
        logger.warning("Reward function client not initialized or model name not found.")
        return False

    judge_prompt = get_acc_prompt(answer, ground_truth, question)

    try:
        chat_response = client.chat.completions.create(
            model=model_name,
            messages=[
                {"role": "system", "content": "You are a helpful assistant."},
                {"role": "user", "content": judge_prompt},
            ],
            seed=random.randint(0, 1000000),
            temperature=0.0,
            extra_body={
                "chat_template_kwargs": {"enable_thinking": False},
                "reasoning_effort": "low",
            },
        )
        response = chat_response.choices[0].message.content.strip()
    except Exception as e:
        logger.warning(f" [WARNING] Chat completion request failed: {e}")
        return False
    # Parse LLM judge response
    if re.search(r"\bCORRECT\b", response, re.IGNORECASE):
        return True
    elif re.search(r"\bINCORRECT\b", response, re.IGNORECASE):
        return False
    else:
        logger.warning(
            f" [WARNING] Judgement format error. Expected 'CORRECT' or 'INCORRECT'.\n"
            f"Response: '{response}'\n"
            f"Model Answer: '{answer}'\n"
            f"Ground Truth: '{ground_truth}'"
        )
        return False


if __name__ == "__main__":
    # Smoke test: needs a judge server at $LLM_JUDGE_BASE.
    question = "What is the color of the tissue box?\n(A) gray\n(B) white\n(C) black\n(D) blue"
    print("judge model:", model_name or "(none reachable)")
    print("'blue' vs '(D) blue':", judge_acc(question, "blue", "(D) blue"))
    print("'gray' vs '(D) blue':", judge_acc(question, "gray", "(D) blue"))
