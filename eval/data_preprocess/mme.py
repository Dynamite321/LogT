import argparse
import json
import os

# Same default as logt_vllm_inference.py: $DATA_ROOT, else <repo>/verl/data.
DATA_ROOT = os.environ.get("DATA_ROOT", os.path.normpath(os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "..", "verl", "data")))

parser = argparse.ArgumentParser()
parser.add_argument("--input_dir", type=str, default=os.path.join(DATA_ROOT, "MME-RealWorld-Lite"),
                    help="MME-RealWorld-Lite folder; reads data/MME-RealWorld-Lite.json, writes data/test_questions.jsonl")
args = parser.parse_args()
data_dir = os.path.join(args.input_dir, "data")

with open(os.path.join(data_dir, "MME-RealWorld-Lite.json"), "r") as f:
    data = json.load(f)

new_data = []
for entry in data:
    image = f"imgs/{entry['Image']}"
    text = entry["Text"] + "\n" + "\n".join(entry["Answer choices"]).strip()
    label = entry["Ground truth"]
    if label == "A":
        label = entry["Answer choices"][0]
    elif label == "B":
        label = entry["Answer choices"][1]
    elif label == "C":
        label = entry["Answer choices"][2]
    elif label == "D":
        label = entry["Answer choices"][3]
    elif label == "E":
        label = entry["Answer choices"][4]
    assert len(entry["Answer choices"]) <= 5, f"{text} {entry['Answer choices']} {entry['Ground truth']} not in {label}"
    assert f"({entry['Ground truth']})" in label, f"{text} {entry['Answer choices']} {entry['Ground truth']} not in {label}"
    category = entry["Category"]
    qid = entry["Question_id"]
    new_data.append({
        "image": image,
        "text": text,
        "label": label,
        "category": category,
        "question_id": qid,
    })

output_path = os.path.join(data_dir, "test_questions.jsonl")
with open(output_path, "w") as f:
    for entry in new_data:
        f.write(json.dumps(entry) + "\n")
print(f"Saved {len(new_data)} entries to {output_path}")
