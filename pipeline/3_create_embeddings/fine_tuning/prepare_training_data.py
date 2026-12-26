"""Prepare the random split for triplet loss or cross-entropy fine-tuning."""

import argparse
import json
from collections import defaultdict
from pathlib import Path
from random import Random


STAGE = Path(__file__).resolve().parents[1]
SPLIT_DIR = STAGE.parent / "2_split_dataset" / "random"
OUTPUT_DIR = STAGE / "outputs" / "training_data"


def read_split(partition):
    with (SPLIT_DIR / f"{partition}.jsonl").open(encoding="utf-8") as file:
        return [json.loads(line) for line in file if line.strip()]


def write_jsonl(path, rows):
    with path.open("w", encoding="utf-8") as file:
        for row in rows:
            file.write(json.dumps(row, ensure_ascii=False) + "\n")


def make_triplets(rows):
    by_intent = defaultdict(list)
    for row in rows:
        by_intent[row["intent_id"]].append(row["text"])

    for intent, texts in by_intent.items():
        if intent == "oos" or len(texts) < 2:
            continue

        # Match the original experiment. OOS can be sampled as a negative.
        negatives = [row["text"] for row in rows if row["intent_id"] != intent]
        random = Random(42)
        for index, anchor in enumerate(texts):
            yield {
                "anchor": anchor,
                "positive": texts[(index + 1) % len(texts)],
                "negative": random.choice(negatives),
            }


def prepare_cross_entropy(output, train, validation):
    intents = sorted({row["intent_id"] for row in train})
    if "oos" not in intents:
        raise ValueError("The training split must include OOS examples.")
    label_ids = {intent: index for index, intent in enumerate(intents)}
    for partition, rows in (("train", train), ("validation", validation)):
        encoded = ({"text": row["text"], "label": label_ids[row["intent_id"]]} for row in rows)
        write_jsonl(output / f"{partition}.jsonl", encoded)
    (output / "label_to_id.json").write_text(json.dumps(label_ids, indent=2) + "\n", encoding="utf-8")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("objective", choices=("triplet", "cross_entropy"))
    args = parser.parse_args()
    train, validation = read_split("train"), read_split("validation")
    output = OUTPUT_DIR / args.objective
    output.mkdir(parents=True, exist_ok=True)
    if args.objective == "triplet":
        write_jsonl(output / "train_triplets.jsonl", make_triplets(train))
        write_jsonl(output / "val_triplets.jsonl", make_triplets(validation))
    else:
        prepare_cross_entropy(output, train, validation)
    print(f"Prepared {args.objective} inputs in {output}")


if __name__ == "__main__":
    main()
