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
from PIL import Image
from math import floor, ceil

import datasets

from verl.utils.hdfs_io import copy, makedirs
from verl.tools.utils.zoom_in_utils import PROMPT, normalize_bbox, denormalize_bbox, upscale_bbox, IoS, IoU

MIN_PIXELS = 112 * 112
MAX_PIXELS = 8192*28*28


def pad_bbox(bbox, image_size, margin=0.1):
    x1, y1, x2, y2 = bbox
    bbox_w, bbox_h = x2 - x1, y2 - y1
    new_x1 = floor(x1 - bbox_w * margin)
    new_y1 = floor(y1 - bbox_h * margin)
    new_x2 = ceil(x2 + bbox_w * margin)
    new_y2 = ceil(y2 + bbox_h * margin)
    new_x1, new_y1, new_x2, new_y2 = max(0, new_x1), max(0, new_y1), min(image_size[0], new_x2), min(image_size[1], new_y2)
    return [new_x1, new_y1, new_x2, new_y2]


def resize_bbox(bbox, image_size):
    bbox = pad_bbox(bbox, image_size)
    bbox = upscale_bbox(bbox, image_size)
    return bbox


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
    parser.add_argument("--min_pixels", default=MIN_PIXELS)
    parser.add_argument("--max_pixels", default=MAX_PIXELS)
    parser.add_argument("--hdfs_dir", default=None)
    args = parser.parse_args()
    min_pixels = args.min_pixels
    max_pixels = args.max_pixels
    data_source = "craigwu/vstar_bench"
    dataset = datasets.load_dataset(data_source)
    test_dataset = dataset["test"]

    with open(os.path.join(os.path.dirname(os.path.abspath(__file__)), "vstar_stats.json"), "r") as f:
        vstar_stats = json.load(f)

    instruction_following = (
        r"Please reason step by step. "
        r"The final answer **MUST** be put in \boxed{}."
    )

    # add a row to each data item that represents a unique id
    def make_map_fn(split="train"):
        def process_fn(example, idx):
            qid = str(example.pop("question_id"))
            problem = example.pop("text")
            problem = problem.replace("Answer with the option's letter from the given choices directly.", "").strip()
            answer = example.pop("label")
            choice_content = extract_choice_content(problem, answer)
            image = os.path.join(args.local_dir, example.pop("image"))
            input_image = Image.open(image)
            stat = vstar_stats[int(qid)]
            assert stat["qid"] == qid, f"qid {qid} not found in vstar_stats"

            object_images = []
            for i, bbox in enumerate([denormalize_bbox(stat["gt_union_bbox"], input_image.size)]):
            # for i, bbox in enumerate(stat["bbox"]):
                resized_bbox = resize_bbox(bbox, input_image.size)
                cropped_image = input_image.crop(resized_bbox)
                cropped_image.save(os.path.join(args.local_dir, "objects", f"{qid}_{i}.png"))
                object_images.append(
                    {
                        "type": "image",
                        "image": os.path.join(args.local_dir, "objects", f"{qid}_{i}.png"),
                        "min_pixels": min_pixels,
                        "max_pixels": max_pixels,
                    }
                )

            if len(stat["bbox"]) == 1:
                object_prompt = f"<image>Here is a image cropped from the original image with the target object."
            else:
                # object_prompt = (
                #     f"<image>Here is a image cropped from the original image with the first target object.\n\n"
                #     f"<image>Here is a image cropped from the original image with the second target object."
                # )
                object_prompt = (
                    f"<image>Here is a image cropped from the original image with target objects."
                )
            
            prompt = "<image>" + problem + "\n\n" + object_prompt + "\n\n" + instruction_following

            ground_truth = [
                answer,
                choice_content,
                f"{answer}. {choice_content}",
                f"({answer}) {choice_content}",
            ]

            data = {
                "data_source": "vstar",
                "prompt": [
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
                    },
                    *object_images,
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
                                "gt_bbox": stat["gt_bbox"],
                                "gt_union_bbox": stat["gt_union_bbox"],
                            },
                            "execute_kwargs": {
                                "image_path": image,
                            },
                            # "calc_reward_kwargs": {},
                            # "release_kwargs": {},
                        },
                    },
                    "need_tool_calls": True,
                },
            }
            return data

        return process_fn

    os.makedirs(os.path.join(args.local_dir, "objects"), exist_ok=True)
    test_dataset = test_dataset.map(function=make_map_fn("test"), with_indices=True, num_proc=8)
    local_dir = args.local_dir
    hdfs_dir = args.hdfs_dir
    test_dataset.to_parquet(os.path.join(local_dir, f"verl_test_w_objects.parquet"))
    test_dataset.to_json(os.path.join(local_dir, f"verl_test_w_objects.jsonl"), lines=True)
    if hdfs_dir is not None:
        makedirs(hdfs_dir)
        copy(src=local_dir, dst=hdfs_dir)
