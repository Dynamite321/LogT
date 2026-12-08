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
Preprocess the HR-Bench (4K/8K) dataset to parquet format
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

if __name__ == "__main__":
    random.seed(42)
    
    parser = argparse.ArgumentParser()
    parser.add_argument("--local_dir", default="data/hrbench/hrbench")
    parser.add_argument("--tag", default="4k")
    parser.add_argument("--system_prompt", default="tool", choices=list(PROMPT_DICT))
    parser.add_argument("--min_pixels", default=MIN_PIXELS)
    parser.add_argument("--max_pixels", default=MAX_PIXELS)
    parser.add_argument("--crop_min_pixels", default=None)
    parser.add_argument("--crop_max_pixels", default=None)
    parser.add_argument("--hdfs_dir", default=None)
    args = parser.parse_args()
    args.local_dir = f"{args.local_dir}_{args.tag}"
    min_pixels = args.min_pixels
    max_pixels = args.max_pixels
    crop_min_pixels = args.crop_min_pixels
    crop_max_pixels = args.crop_max_pixels
    dataset = datasets.load_dataset(
        "json",
        data_files={f"{args.local_dir}/test_questions.jsonl"},
        split="train",
    )

    # Deduplicate: every 4 questions are duplicates with shuffled choices
    # Randomly sample 1 out of every 4 questions
    num_groups = len(dataset) // 4
    indices_to_keep = []
    for group_idx in range(num_groups):
        offset = random.randint(0, 3)
        indices_to_keep.append(group_idx * 4 + offset)
    dataset = dataset.select(indices_to_keep)
    print(f"After deduplication: kept {len(dataset)} questions (randomly sampled 1 out of every 4)")

    instruction_following = PROMPT_DICT[args.system_prompt]

    # add a row to each data item that represents a unique id
    def make_map_fn(split="train"):
        def process_fn(example, idx):
            qid = example.pop("question_id")
            problem = example.pop("text").replace("<image>", "").strip()
            answer = example.pop("label").strip()

            prompt = (
                "Input image (image_id 0): <image>\n"
                "Input image size: {w}x{h}\n"
                "Question: {question}"
            )

            ground_truth = [
                answer,
            ]
            
            image = os.path.join(args.local_dir, example.pop("image"))
            input_image = Image.open(image)
            w, h = input_image.size
            new_h, new_w = smart_resize(h, w, factor=28, min_pixels=MIN_PIXELS, max_pixels=MAX_PIXELS)
            prompt = prompt.format(w=new_w, h=new_h, question=problem) + "\n\n" + instruction_following

            data = {
                "data_source": f"hrbench_{args.tag.lower()}",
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

    dataset = dataset.map(function=make_map_fn("train"), with_indices=True, num_proc=8)

    local_dir = args.local_dir
    hdfs_dir = args.hdfs_dir
    dataset.to_parquet(os.path.join(local_dir, f"verl_test_sys_{args.system_prompt}.parquet"))
    dataset.to_json(os.path.join(local_dir, f"verl_test_sys_{args.system_prompt}.jsonl"), lines=True)
    if hdfs_dir is not None:
        makedirs(hdfs_dir)
        copy(src=local_dir, dst=hdfs_dir)
