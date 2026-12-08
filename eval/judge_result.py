import os
import json
import argparse
import requests
import re
import numpy as np
import multiprocessing
multiprocessing.set_start_method('spawn', force=True)
from tqdm import tqdm
from openai import OpenAI

parser = argparse.ArgumentParser()
parser.add_argument('--save_dir', type=str, required=True,
                    help='Output folder of logt_vllm_inference.py (with its benchmark suffix, e.g. results/logt_vstar); the judged files are written there too')
parser.add_argument('--save_name', type=str, default='model', help='--save_name given to logt_vllm_inference.py')
parser.add_argument('--bench_name', type=str, default='vstar', choices=['vstar', 'visual_probe', 'hrbench', 'mme'])
parser.add_argument('--tag', type=str, default=None, help='Split label for the report, e.g. Easy/Medium/Hard (visual_probe) or 4k/8k (hrbench)')
parser.add_argument('--api_key', type=str, default='EMPTY', help='API key')
parser.add_argument('--api_url', type=str, default='http://127.0.0.1:18901/v1', help='API URL')
parser.add_argument('--eval_model_name', type=str, default=None, help='Judge model name (default: the first model the server lists)')
parser.add_argument('--num_workers', type=int, default=1)
args = parser.parse_args()

openai_api_key = args.api_key
openai_api_base = args.api_url
client = OpenAI(
    api_key=openai_api_key,
    base_url=openai_api_base,
)
if args.eval_model_name is None:
    response = requests.get(f"{openai_api_base}/models")
    models = response.json()
    eval_model_name = models['data'][0]['id']
else:
    eval_model_name = args.eval_model_name

# Set test types based on benchmark
if args.bench_name == 'vstar':
    test_types = ['direct_attributes', 'relative_position']
    per_type_acc = {}
    for test_type in test_types:
        per_type_acc[test_type] = []
else:
    test_types = None  # non-vstar benchmarks don't use type splitting

all_acc = []
bench_label = f"{args.bench_name} {args.tag}" if args.tag else args.bench_name


def extract_answer(text):
    if '\\boxed' in text:
        text = text.split('\\boxed{')[1].split('}')[0]
        return text
    match = re.search(r"<answer>\s*(.*?)\s*</answer>", text)
    if match:
        answer = match.group(1)
    else:
        answer = text
    return answer


def get_chat_template():
    chat_template = """Below are two answers to a question. Question is [Question], [Standard Answer] is the standard answer to the question, and [Model_answer] is the answer extracted from a model's output to this question.  Determine whether these two answers are consistent.
Note that [Model Answer] is consistent with [Standard Answer] whenever they are essentially the same. If the meaning is expressed in the same way, it is considered consistent, for example, 'pink' and 'it is pink'.
If they are consistent, Judement is 1; if they are different, Judement is 0. Just output Judement and don't output anything else.\n\n"""
    return chat_template


def get_gpt4_score_ICE():
    example_1 = """[Question]: Is the countertop tan or blue?
[Standard Answer]: (A) The countertop is tan.
[Model_answer]: tan
Judgement: 1"""

    example_2 = """[Question]: On which side of the picture is the barrier?
[Standard Answer]: B. The barrier is on the left side of the picture.
[Model_answer]: B
Judgement: 1"""

    example_3 = """[Question]: Is the kite brown and large?
[Standard Answer]: (A) Yes, the kite is brown and large.
[Model_answer]: Yes
Judgement: 1"""

    example_4 = """[Question]: Are the spots on a giraffe?
[Standard Answer]: C. No, the spots are on a banana.
[Model_answer]: no
Judgement: 1"""

    example_5 = """[Question]: Who is wearing pants?
[Standard Answer]: (D) The boy is wearing pants.
[Model_answer]: (D) The girl in the picture is wearing pants.
Judgement: 0"""

    example_6 = """[Question]: Is the man phone both blue and closed?
[Standard Answer]: (B) Yes, the man phone is both blue and closed.
[Model_answer]: No.
Judgement: 0"""

    example_7 = """[Question]: What color is the towel in the center of the picture?
[Standard Answer]: (A) The towel in the center of the picture is blue.
[Model_answer]: The towel in the center of the picture is pink.
Judgement: 0"""

    return [example_1, example_2, example_3, example_4, example_5, example_6, example_7]

def get_prompt(predict_str, ground_truth, question):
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


def extract_options(text):
    pattern = r"\(([A-D])\)\s+([^\n]+)"
    matches = re.findall(pattern, text)

    options = {key: value for key, value in matches}
    return options


result_root_path = args.save_dir

if args.bench_name == 'vstar':
    error_nums_type = {}
    for test_type in test_types:
        error_nums_type[test_type] = 0
else:
    error_nums = 0


def process(line):
    line = line.strip()
    data = json.loads(line)
    question = data['question']
    answer = data['answer']
    pred_ans = data['pred_ans']

    if args.bench_name == 'vstar':
        options = extract_options(question)
        answer_with_text = options[answer]
        answer_with_text = f'({answer}) {answer_with_text}'
    else:
        answer_with_text = answer

    pred_ans = pred_ans.replace("<|im_end|>", "")
    pred_ans = extract_answer(pred_ans)

    acc_reward = 0.0

    full_prompt = get_prompt(pred_ans, answer_with_text, question)

    chat_response = client.chat.completions.create(
        model=eval_model_name,
        messages=[
            {"role": "system", "content": "You are a helpful assistant."},
            {"role": "user", "content": full_prompt},
        ],
        temperature=0.0,
    )
    response = chat_response.choices[0].message.content.strip()
    has_error = 'ERROR' in pred_ans

    if 'Judgement:' in response:
        response = response.split('Judgement:')[-1].strip()
        if '1' in response:
            acc_reward = 1.0
        elif '0' in response:
            acc_reward = 0.0
        else:
            print(f' [WARNING] resp format error {response=}')
            acc_reward = 0.0
    else:
        if response == '1':
            acc_reward = 1.0
        elif response == '0':
            acc_reward = 0.0
        else:
            print(f' [WARNING] resp format error {response=}')
            acc_reward = 0.0

    print(f"[INFO] pred_ans: {pred_ans}\nanswer: {answer_with_text}\nacc_reward: {acc_reward}")
    print(f"--------------------------------")

    return acc_reward, data, has_error


if __name__ == '__main__':
    error_preds = []
    correct_preds = []

    if args.bench_name == 'vstar':
        # V* benchmark: process each test type separately
        for test_type in test_types:
            save_name = f"result_{test_type}_{args.save_name}.jsonl"
            desc = f"Judging V* {test_type}"
            
            result_path = os.path.join(result_root_path, save_name)
            save_json = []
            pool = multiprocessing.Pool(processes=args.num_workers)
            with open(result_path, 'r') as f:
                lines = f.readlines()

            with tqdm(total=len(lines), desc=desc) as pbar:
                for result in pool.imap(process, lines):
                    if result is not None:
                        acc_reward, data, has_error = result
                        acc = acc_reward
                        all_acc.append(acc)
                        per_type_acc[test_type].append(acc)
                        if has_error:
                            error_nums_type[test_type] += 1
                        if acc_reward != 1.0:
                            error_preds.append({'image': data['image'], 'pred_ans': data['pred_ans'], 'question': data['question'], 'answer': data['answer']})
                        else:
                            correct_preds.append({'image': data['image'], 'pred_ans': data['pred_ans'], 'question': data['question'], 'answer': data['answer']})
                        data['acc'] = acc

                        save_json.append(data)
                        pbar.update(1)

            pool.close()
            pool.join()

            with open(os.path.join(result_root_path, save_name.replace('.jsonl', '_acc.jsonl')), 'w') as f:
                for item in save_json:
                    f.write(json.dumps(item) + '\n')
    else:
        # Non-vstar benchmarks: single file, no test type splitting
        save_name = f"result_{args.save_name}.jsonl"
        desc = f"Judging {bench_label}"
        
        result_path = os.path.join(result_root_path, save_name)
        save_json = []
        pool = multiprocessing.Pool(processes=args.num_workers)
        with open(result_path, 'r') as f:
            lines = f.readlines()

        with tqdm(total=len(lines), desc=desc) as pbar:
            for result in pool.imap(process, lines):
                if result is not None:
                    acc_reward, data, has_error = result
                    acc = acc_reward
                    all_acc.append(acc)
                    if has_error:
                        error_nums += 1
                    if acc_reward != 1.0:
                        error_preds.append({'image': data['image'], 'pred_ans': data['pred_ans'], 'question': data['question'], 'answer': data['answer']})
                    else:
                        correct_preds.append({'image': data['image'], 'pred_ans': data['pred_ans'], 'question': data['question'], 'answer': data['answer']})
                    data['acc'] = acc

                    save_json.append(data)
                    pbar.update(1)

        pool.close()
        pool.join()

        with open(os.path.join(result_root_path, save_name.replace('.jsonl', '_acc.jsonl')), 'w') as f:
            for item in save_json:
                f.write(json.dumps(item) + '\n')

    final_acc = {}
    if args.bench_name == 'vstar':
        for test_type in test_types:
            print(f"Accuracy for {test_type}: {np.mean(per_type_acc[test_type]) * 100:.2f}%")
            final_acc[test_type] = np.mean(per_type_acc[test_type]) * 100
        print(f"Overall Accuracy: {np.mean(all_acc) * 100:.2f}%")
        final_acc['overall'] = np.mean(all_acc) * 100
        print(error_nums_type)
        final_acc['error_nums'] = error_nums_type
    else:
        print(f"Accuracy for {bench_label}: {np.mean(all_acc) * 100:.2f}%")
        if args.tag:
            final_acc[args.tag] = np.mean(all_acc) * 100
        final_acc['overall'] = np.mean(all_acc) * 100
        print(f"Error count: {error_nums}")
        final_acc['error_nums'] = error_nums
    
    final_acc['error_preds'] = error_preds
    final_acc['correct_preds'] = correct_preds

    with open(os.path.join(result_root_path, 'final_acc.json'), 'w') as f:
        json.dump(final_acc, f, indent=4)
