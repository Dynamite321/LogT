# Copyright 2023-2025 SGLang Team
# Copyright Amazon.com, Inc. or its affiliates.
# Copyright 2025 Reallm Labs Ltd. or its affiliates
# Copyright 2025 ModelBest Inc. and/or its affiliates
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

"""
Preprocess the V-Star dataset to parquet format
"""

import argparse
import os
import json
import random
import re
from copy import deepcopy

import datasets
from PIL import Image
from qwen_vl_utils import smart_resize

from verl.utils.hdfs_io import copy, makedirs
from verl.tools.utils.zoom_in_utils import PROMPT

MIN_PIXELS = 112 * 112
MAX_PIXELS = 5120 * 28 * 28

PROMPT_DICT = {
    "tool": PROMPT.TOOL_INSTRUCTION,
}

def shuffle_choices_vstar(example):
    """Shuffle the choices of the multiple choice question for vstar format,
    and modify the answer to the shuffled choices accordingly.
    Handles questions with '(A)', '(B)', etc. format.
    
    Example:
    Input:
    problem: "What is the material of the glove?\\n(A) rubber\\n(B) cotton\\n(C) kevlar\\n(D) leather\\nAnswer with the option's letter from the given choices directly."
    answer: "A"
    Output:
    problem: "What is the material of the glove?\\n(A) cotton\\n(B) rubber\\n(C) kevlar\\n(D) leather\\nAnswer with the option's letter from the given choices directly."
    answer: "B"
    """
    problem = example.get("text", "")
    answer = example.get("label", "")
    
    try:
        # Check if this is a multiple choice question
        if not (re.search(r'\([ABCD]\)', problem) and answer in ['A', 'B', 'C', 'D']):
            return example
        
        # Find all choices in the format "(A) choice text"
        choice_pattern = r'\(([ABCD])\)\s*([^\n\(]+?)(?=\n\([ABCD]\)|\nAnswer|$)'
        matches = re.findall(choice_pattern, problem, re.DOTALL)
        
        if len(matches) < 2 or len(matches) > 4:
            return example
            
        # Extract choices and available letters
        original_choices = {}
        available_letters = []
        
        for letter, content in matches:
            content = content.strip()
            content = re.sub(r'\s+', ' ', content).strip()
            if content:
                original_choices[letter] = content
                available_letters.append(letter)
        
        if len(original_choices) != len(available_letters) or answer not in available_letters:
            return example
        
        # Shuffle the choice contents while keeping letters in order
        choice_contents = [original_choices[letter] for letter in available_letters]
        random.shuffle(choice_contents)
        
        # Create new mapping
        new_choices = {}
        for i, letter in enumerate(available_letters):
            new_choices[letter] = choice_contents[i]
        
        # Find the new answer letter
        original_choice_content = original_choices[answer]
        new_answer = None
        for letter, content in new_choices.items():
            if content == original_choice_content:
                new_answer = letter
                break
        
        if new_answer is None:
            return example
        
        # Reconstruct the problem with shuffled choices
        # First, find where choices start and end
        first_choice_match = re.search(r'\([ABCD]\)', problem)
        if not first_choice_match:
            return example
            
        choices_start = first_choice_match.start()
        
        # Find where choices end (before "Answer" or end of string)
        answer_instruction_match = re.search(r'\nAnswer with the option\'s letter', problem)
        if answer_instruction_match:
            choices_end = answer_instruction_match.start()
            suffix = problem[choices_end:]
        else:
            choices_end = len(problem)
            suffix = ""
        
        # Extract the prefix (question text before choices)
        prefix = problem[:choices_start]
        
        # Reconstruct with shuffled choices
        new_choices_text = ""
        for i, letter in enumerate(available_letters):
            if i > 0:
                new_choices_text += "\n"
            new_choices_text += f"({letter}) {new_choices[letter]}"
        
        new_problem = prefix + new_choices_text + suffix
        
        # Update the example
        new_example = example.copy()
        new_example["text"] = new_problem
        new_example["label"] = new_answer
        
        return new_example
        
    except Exception as e:
        # If anything goes wrong, return the original example
        return example


def extract_choice_content(problem, answer):
    """Extract the text content of the choice corresponding to the answer letter.
    
    Args:
        problem (str): The problem text containing choices in format "(A) content"
        answer (str): The answer letter (A, B, C, or D)
    
    Returns:
        str: The choice content for the given letter, or None if not found
    """
    try:
        # Find all choices in the format "(A) choice text"
        choice_pattern = r'\(([ABCD])\)\s*([^\n\(]+?)(?=\n\([ABCD]\)|\nAnswer|$)'
        matches = re.findall(choice_pattern, problem, re.DOTALL)
        
        for letter, content in matches:
            if letter == answer:
                return content.strip()
        
        return None
    except Exception:
        return None


if __name__ == "__main__":
    random.seed(42)
    
    parser = argparse.ArgumentParser()
    parser.add_argument("--local_dir", default="data/vstar_bench")
    parser.add_argument("--system_prompt", default="tool", choices=list(PROMPT_DICT))
    parser.add_argument("--min_pixels", default=MIN_PIXELS)
    parser.add_argument("--max_pixels", default=MAX_PIXELS)
    parser.add_argument("--crop_min_pixels", default=None)
    parser.add_argument("--crop_max_pixels", default=None)
    parser.add_argument("--shuffle", action="store_true")
    parser.add_argument("--hdfs_dir", default=None)
    args = parser.parse_args()
    min_pixels = args.min_pixels
    max_pixels = args.max_pixels
    crop_min_pixels = args.crop_min_pixels
    crop_max_pixels = args.crop_max_pixels
    shuffle = args.shuffle
    data_source = "craigwu/vstar_bench"
    dataset = datasets.load_dataset(data_source)
    test_dataset = dataset["test"]

    with open(os.path.join(os.path.dirname(os.path.abspath(__file__)), "vstar_stats.json"), "r") as f:
        vstar_stats = json.load(f)

    instruction_following = PROMPT_DICT[args.system_prompt]

    # add a row to each data item that represents a unique id
    def make_map_fn(split="train"):
        def process_fn(example, idx):
            original_example = deepcopy(example)
            if shuffle:
                shuffled_example = shuffle_choices_vstar(example)
            else:
                shuffled_example = example

            # Check if the question was actually shuffled
            text_changed = original_example.get("text", "") != shuffled_example.get("text", "")
            label_changed = original_example.get("label", "") != shuffled_example.get("label", "")

            if text_changed or label_changed:
                shuffle_log_file = "logs/vstar_shuffle_log.log"
                try:
                    # Create logs directory if it doesn't exist
                    os.makedirs(os.path.dirname(shuffle_log_file), exist_ok=True)
                    with open(shuffle_log_file, "a", encoding="utf-8") as f:
                        f.write(f"="*80 + "\n")
                        f.write(f"Example ID: {original_example.get('question_id', 'unknown')}\n")
                        f.write(f"Index: {idx}\n")
                        f.write(f"="*80 + "\n")
                        f.write(f"ORIGINAL TEXT:\n{original_example.get('text', '')}\n\n")
                        f.write(f"ORIGINAL LABEL:\n{original_example.get('label', '')}\n\n")
                        f.write(f"SHUFFLED TEXT:\n{shuffled_example.get('text', '')}\n\n")
                        f.write(f"SHUFFLED LABEL:\n{shuffled_example.get('label', '')}\n\n")
                        f.write("\n")
                except Exception as e:
                    print(f"Warning: Could not write to shuffle log file: {e}")

            qid = str(shuffled_example.pop("question_id"))
            problem = shuffled_example.pop("text")
            answer = shuffled_example.pop("label")
            choice_content = extract_choice_content(problem, answer)

            problem_for_prompt = problem.replace("Answer with the option's letter from the given choices directly.", "").strip()
            
            prompt = (
                "Input image (image_id 0): <image>\n"
                "Input image size: {w}x{h}\n"
                "Question: {question}"
            )

            ground_truth = [
                f"({answer}) {choice_content}",
            ]
            
            image = os.path.join(args.local_dir, shuffled_example.pop("image"))
            input_image = Image.open(image)
            w, h = input_image.size
            new_h, new_w = smart_resize(h, w, factor=28, min_pixels=MIN_PIXELS, max_pixels=MAX_PIXELS)
            prompt = prompt.format(w=new_w, h=new_h, question=problem_for_prompt) + "\n\n" + instruction_following
            stat = vstar_stats[int(qid)]
            assert stat["qid"] == qid, f"qid {qid} not found in vstar_stats"

            data = {
                "data_source": "vstar",
                "agent_name": "tool_agent",
                "prompt": [
                    {
                        "role": "system",
                        "content": "You are a helpful assistant."
                    },
                    {
                        "role": "user",
                        "content": prompt,
                    },
                ],
                "images": [
                    {
                        "type": "image",
                        "image": image,
                        "min_pixels": min_pixels,
                        "max_pixels": max_pixels,
                    }
                ],
                "reward_model": {"style": "rule", "ground_truth": ground_truth},
                "extra_info": {
                    "split": split,
                    "index": idx,
                    "answer": answer,
                    "question": problem_for_prompt,
                    "need_tools_kwargs": True,
                    "tools_kwargs": {
                        "zoom_in": {
                            "create_kwargs": {
                                "gt_bbox": stat["gt_bbox"],
                                "gt_union_bbox": stat["gt_union_bbox"],
                                "min_pixels": crop_min_pixels if crop_min_pixels is not None else 112*112,
                                "max_pixels": crop_max_pixels if crop_max_pixels is not None else 2048*28*28,
                            },
                            "execute_kwargs": {
                                "image_path": image,
                            },
                            # "calc_reward_kwargs": {},
                            # "release_kwargs": {},
                        },
                    },
                    "need_tool_calls": True,
                    "use_think_tag": True,
                    "use_answer_tag": True,
                    "use_judge": True,
                },
            }
            return data

        return process_fn

    test_dataset = test_dataset.map(function=make_map_fn("test"), with_indices=True, num_proc=8)
    local_dir = args.local_dir
    hdfs_dir = args.hdfs_dir
    test_dataset.to_parquet(os.path.join(local_dir, f"verl_test_sys_{args.system_prompt}{'_shuffle' if shuffle else ''}.parquet"))
    test_dataset.to_json(os.path.join(local_dir, f"verl_test_sys_{args.system_prompt}{'_shuffle' if shuffle else ''}.jsonl"), lines=True)
    if hdfs_dir is not None:
        makedirs(hdfs_dir)
        copy(src=local_dir, dst=hdfs_dir)
