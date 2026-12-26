"""Export Czech out-of-scope examples from CS SQuAD."""

import json
from pathlib import Path

from datasets import load_dataset


dataset = load_dataset(
    "fewshot-goes-multilingual/cs_squad-3.0",
    split="train",
)
candidates = dataset.shuffle(seed=42).select(range(200))

# Resolve the output path relative to this stage.
output_path = Path(__file__).resolve().parent / "raw" / "dataset_OOS.jsonl"
output_path.parent.mkdir(parents=True, exist_ok=True)

with output_path.open("w", encoding="utf-8") as f:
    for row in candidates:
        record = {
            "text": row["question"],
            "intent_id": "oos",
            "main_intent": "out_of_scope",
        }

        f.write(json.dumps(record, ensure_ascii=False) + "\n")

print(f"Wrote {len(candidates)} examples to {output_path}")
