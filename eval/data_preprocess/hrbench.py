import argparse
import datasets
import json
import base64
import os
from tqdm import tqdm

# Same default as logt_vllm_inference.py: $DATA_ROOT, else <repo>/verl/data.
DATA_ROOT = os.environ.get("DATA_ROOT", os.path.normpath(os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "..", "verl", "data")))

parser = argparse.ArgumentParser()
parser.add_argument("--resolution", choices=["4k", "8k"], default="4k", help="HR-Bench resolution split to use")
parser.add_argument("--output_dir", type=str, default=os.path.join(DATA_ROOT, "hrbench"), help="Root output directory (default: <DATA_ROOT>/hrbench)")
args = parser.parse_args()

split_name = f"hrbench_{args.resolution}"
split_dir = os.path.join(args.output_dir, split_name)
images_dir = os.path.join(split_dir, "images")
os.makedirs(images_dir, exist_ok=True)

dataset = datasets.load_dataset("DreamMr/HR-Bench", split=split_name)

output_data = []

for entry in tqdm(dataset, total=len(dataset)):
    index = entry["index"]
    question = entry["question"]
    choice_a = entry["A"]
    choice_b = entry["B"]
    choice_c = entry["C"]
    choice_d = entry["D"]
    answer = entry["answer"]
    image_data = base64.b64decode(entry["image"])

    image_path = f"images/{index}.jpg"
    text = f"{question}\n(A) {choice_a}\n(B) {choice_b}\n(C) {choice_c}\n(D) {choice_d}"

    with open(os.path.join(images_dir, f"{index}.jpg"), "wb") as f:
        f.write(image_data)

    if answer == "A":
        answer = f"(A) {choice_a}"
    elif answer == "B":
        answer = f"(B) {choice_b}"
    elif answer == "C":
        answer = f"(C) {choice_c}"
    elif answer == "D":
        answer = f"(D) {choice_d}"
    else:
        raise ValueError(f"Invalid answer: {answer}")

    output_data.append({
        "image": image_path,
        "text": text,
        "category": split_name,
        "question_id": str(index),
        "label": answer,
    })

output_path = os.path.join(split_dir, "test_questions.jsonl")
with open(output_path, "w") as f:
    for entry in output_data:
        f.write(json.dumps(entry) + "\n")

print(f"Saved {len(output_data)} entries to {output_path}")
