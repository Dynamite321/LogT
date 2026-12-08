import argparse
import json
import os

# Same default as logt_vllm_inference.py: $DATA_ROOT, else <repo>/verl/data.
DATA_ROOT = os.environ.get("DATA_ROOT", os.path.normpath(os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "..", "verl", "data")))

parser = argparse.ArgumentParser()
parser.add_argument("--difficulty", choices=["easy", "medium", "hard"], default="medium", help="VisualProbe difficulty tag")
parser.add_argument("--input_dir", type=str, default=DATA_ROOT, help="Folder holding the VisualProbe_<Difficulty> downloads (default: DATA_ROOT)")
args = parser.parse_args()

tag = f"VisualProbe_{args.difficulty.capitalize()}"
split_dir = os.path.join(args.input_dir, tag)
os.makedirs(split_dir, exist_ok=True)

input_path = os.path.join(split_dir, "val.json")
with open(input_path, "r") as f:
    data = json.load(f)

output_data = []
for entry in data:
    output_entry = {
        "image": entry["images"][0].replace(f"{tag}/", ""),
        "text": entry["problem"].replace("<image>", "").strip(),
        "category": entry["data_source"],
        "question_id": entry["doc_id"],
        "label": entry["solution"].strip(),
    }
    output_data.append(output_entry)

output_path = os.path.join(split_dir, "test_questions.jsonl")
with open(output_path, "w") as f:
    for entry in output_data:
        f.write(json.dumps(entry) + "\n")

print(f"Saved {len(output_data)} entries to {output_path}")
