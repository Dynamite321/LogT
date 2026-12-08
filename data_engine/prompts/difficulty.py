"""Prompts for avg@8 (avg_at_k.py).

SAMPLE_* are sent to the sampler (Qwen2.5-VL-7B-Instruct, no tools).
ANSWER_JUDGE_PROMPT asks a text-only LLM judge whether a sampled answer matches the reference answer.
"""

SAMPLE_SYSTEM_PROMPT = """You are a helpful assistant."""

SAMPLE_INPUT_PROMPT = """<image>{question}

Please reason step by step. The final answer **MUST** be put in \\boxed{{}}."""

ANSWER_JUDGE_PROMPT = """Below are two answers to a question. Question is [Question], [Standard Answer] is the standard answer to the question, and [Model_answer] is the answer extracted from a model's output to this question. Determine whether these two answers are consistent.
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
