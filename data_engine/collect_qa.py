"""Stage 2: collect the accepted questions of generate_qa.py into one flat list.

Takes one or more generate_qa.py outputs (for example one per shard). An image that appears in several inputs is
kept once (the first time). Each accepted question gets a qid that numbers the accepted questions of its image
from 0.

Output: [{"image_id", "qid", "question", "answer", "question_type", "reference_bboxes", "image_size"}]

    python collect_qa.py --input data/logt/qa_raw.shard*.json --output data/logt/qa.json
"""

import argparse
import collections
import logging

from utils.runner import load_json, save_json, setup_logging

logger = logging.getLogger(__name__)


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--input", nargs="+", required=True, help="generate_qa.py output(s)")
    parser.add_argument("--output", required=True)
    args = parser.parse_args()
    setup_logging()

    seen = set()
    output = []
    for entry in load_json(args.input):
        if entry["image_id"] in seen:
            continue
        seen.add(entry["image_id"])
        accepted = [qa for qa in entry["questions"] if qa.get("valid")]
        for qid, qa in enumerate(accepted):
            output.append(
                {
                    "image_id": entry["image_id"],
                    "qid": qid,
                    "question": qa["question"],
                    "answer": qa["answer"],
                    "question_type": qa["type"],
                    "reference_bboxes": qa["reference_bboxes"],
                    "image_size": entry["image_size"],
                }
            )

    save_json(args.output, output)
    types = collections.Counter(qa["question_type"] for qa in output)
    logger.info(f"{len(output)} questions on {len(seen)} images: {dict(types)}")


if __name__ == "__main__":
    main()
