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
Preprocess the DeepEyes training subset (DeepEyes_train_4K) to parquet format
"""

import argparse
import os
import json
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

def extract_choice_content_deepeyes(problem, answer):
    """Extract the text content of the choice corresponding to the answer letter for DeepEyes format.
    
    Args:
        problem (str): The problem text containing choices in format "A. content"
        answer (str): The answer letter (A, B, C, or D)
    
    Returns:
        str: The choice content for the given letter, or None if not found
    """
    try:
        # Find all choices in the format "A. choice text"
        choice_pattern = r'([ABCD])\.\s*([^\n]+?)(?=\n[ABCD]\.|$)'
        matches = re.findall(choice_pattern, problem, re.DOTALL)
        
        for letter, content in matches:
            if letter == answer:
                return content.strip()
        
        return None
    except Exception:
        return None


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--local_dir", default="data/DeepEyes_train_4K")
    parser.add_argument("--system_prompt", default="tool", choices=list(PROMPT_DICT))
    parser.add_argument("--min_pixels", default=MIN_PIXELS)
    parser.add_argument("--max_pixels", default=MAX_PIXELS)
    parser.add_argument("--crop_min_pixels", default=None)
    parser.add_argument("--crop_max_pixels", default=None)
    parser.add_argument("--hdfs_dir", default=None)
    args = parser.parse_args()
    min_pixels = args.min_pixels
    max_pixels = args.max_pixels
    crop_min_pixels = args.crop_min_pixels
    crop_max_pixels = args.crop_max_pixels
    dataset = datasets.load_dataset(
        "json",
        data_files={f"{args.local_dir}/train.json"},
        split="train",
    )

    instruction_following = PROMPT_DICT[args.system_prompt]

    with open(f"{args.local_dir}/judge.json", "r") as f:
        judge_data = json.load(f)
    avg_at_8 = {(entry["image_id"], entry["qid"]): entry["avg@8"] for entry in judge_data}

    # add a row to each data item that represents a unique id
    def make_map_fn(split="train"):
        def process_fn(example, idx):
            qid = example.pop("doc_id")
            problem = example.pop("problem").replace("<image>", "").strip()
            answer = example.pop("solution").strip()

            # For multiple choice questions, extract choice content and create comprehensive ground truth
            if len(answer) == 1 and answer in ["A", "B", "C", "D"] and "A." in problem:
                if "\nA." not in problem:
                    problem = problem.replace("A.", "\nA.")
                choice_content = extract_choice_content_deepeyes(problem, answer)
                if choice_content:
                    ground_truth = [
                        f"{answer}. {choice_content}",
                    ]
                else:
                    ground_truth = [answer]
            else:
                ground_truth = [answer]

            prompt = (
                "Input image (image_id 0): <image>\n"
                "Input image size: {w}x{h}\n"
                "Question: {question}"
            )
            
            image = os.path.join(os.path.dirname(args.local_dir), example.pop("images")[0])
            input_image = Image.open(image)
            w, h = input_image.size
            new_h, new_w = smart_resize(h, w, factor=28, min_pixels=MIN_PIXELS, max_pixels=MAX_PIXELS)
            prompt = prompt.format(w=new_w, h=new_h, question=problem) + "\n\n" + instruction_following

            data = {
                "data_source": "deepeyes_train",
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
                        "max_pixels": max_pixels
                    }
                ],
                "reward_model": {"style": "rule", "ground_truth": ground_truth},
                "extra_info": {
                    "split": split,
                    "index": idx,
                    "answer": answer,
                    "question": problem,
                    "need_tools_kwargs": True,
                    "tools_kwargs": {
                        "zoom_in": {
                            "create_kwargs": {
                                "gt_bbox": None,
                                "gt_union_bbox": None,
                                "min_pixels": crop_min_pixels if crop_min_pixels is not None else min_pixels,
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

    # Filter out cases where avg@8 is 1 before processing
    def filter_fn(example):
        image_id = example.get("images")[0].split("/")[-1].split(".")[0]
        qid = example.get("doc_id")
        if qid is not None and (image_id, qid) in avg_at_8:
            return avg_at_8[(image_id, qid)] != 1.0
        return True

    dataset = dataset.filter(filter_fn, num_proc=8)
    print(f"Dataset size after filtering out avg@8 == 1: {len(dataset)}")

    # Sample 1000 cases
    if len(dataset) > 1000:
        dataset = dataset.shuffle(seed=42).select(range(1000))
        print(f"Sampled 1000 cases from the filtered dataset")
    else:
        print(f"Dataset has only {len(dataset)} cases, keeping all")

    dataset = dataset.map(function=make_map_fn("train"), with_indices=True, num_proc=8)

    local_dir = args.local_dir
    hdfs_dir = args.hdfs_dir
    dataset.to_parquet(os.path.join(local_dir, f"verl_train_sys_{args.system_prompt}.parquet"))
    dataset.to_json(os.path.join(local_dir, f"verl_train_sys_{args.system_prompt}.jsonl"), lines=True)
    if hdfs_dir is not None:
        makedirs(hdfs_dir)
        copy(src=local_dir, dst=hdfs_dir)
