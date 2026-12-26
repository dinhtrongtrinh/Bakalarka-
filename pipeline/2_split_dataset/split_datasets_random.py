"""Create one stratified random train, validation, and test split."""

# Use JSON for the records, defaultdict for grouping, and Random for the final shuffle.
import json
from collections import defaultdict
from pathlib import Path
from random import Random

# Use the same splitting function for both steps of the per-intent split.
from sklearn.model_selection import train_test_split

# Start at this script's folder so the paths work from any working directory.
curr_dir = Path(__file__).resolve().parent

# Resolve paths relative to this stage.
datasets_dir = curr_dir.parent / "1_create_dataset" / "raw"

# Create the output folder if it does not exist yet.
output_dir = curr_dir / "random"
output_dir.mkdir(parents=True, exist_ok=True)

# Load the three provider datasets and the dedicated OOS dataset.
claude_datasets_dir = datasets_dir / "dataset_claude_claude-haiku-5-5.jsonl"
openai_datasets_dir = datasets_dir / "dataset_openai_gpt-4o-mini.jsonl"
gemini_datasets_dir = datasets_dir / "dataset_gemini_gemini-3.8-flash.jsonl"
oos_datasets_dir = datasets_dir / "dataset_OOS.jsonl"

# Each non-blank JSONL line becomes one dictionary with its original fields.
with open(claude_datasets_dir, "r", encoding="utf-8") as file:
    claude_datasets = [json.loads(line) for line in file if line.strip()]

with open(openai_datasets_dir, "r", encoding="utf-8") as file:
    openai_datasets = [json.loads(line) for line in file if line.strip()]

with open(gemini_datasets_dir, "r", encoding="utf-8") as file:
    gemini_datasets = [json.loads(line) for line in file if line.strip()]

with open(oos_datasets_dir, "r", encoding="utf-8") as file:
    oos_datasets = [json.loads(line) for line in file if line.strip()]

# Combine provider messages into one pool. Regenerated provider files can contain
# synthetic OOS messages, so keep only the OOS examples from the dedicated file.
provider_records = claude_datasets + openai_datasets + gemini_datasets
all_datasets = [record for record in provider_records if record["intent_id"] != "oos"] + oos_datasets

# Group examples by intent, with OOS as its own class.
# defaultdict(list) creates an empty list when an intent ID first appears.
records_by_intent = defaultdict(list)
for record in all_datasets:
    records_by_intent[record["intent_id"]].append(record)

# These lists collect the examples assigned to each split across all intents.
train = []
validation = []
test = []

# Process intent IDs in a fixed order. With fewer than four examples, the first
# split could leave too few examples to fill both validation and test.
for intent_id, records in sorted(records_by_intent.items()):
    if len(records) < 4:
        raise ValueError(f"Intent {intent_id!r} has fewer than four examples.")

    # Assign approximately 70% of each intent to training.
    # Here test_size reserves 30% for the second step. It does not create the final test set.
    # A fixed seed makes the same assignment repeatable for the same input order.
    intent_train, remaining = train_test_split(
        records,
        test_size=0.30,
        shuffle=True,
        random_state=42,
    )

    # Divide the remaining examples between validation and test.
    # Half of the remaining 30% is about 15% of the full intent. If the remainder
    # has an odd size, scikit-learn gives the extra example to test.
    intent_validation, intent_test = train_test_split(
        remaining,
        test_size=0.50,
        shuffle=True,
        random_state=42,
    )

    # extend adds individual examples from this intent to each shared list.
    train.extend(intent_train)
    validation.extend(intent_validation)
    test.extend(intent_test)

    # Print the per-intent counts so you can check how rounding affected the split.
    print(
        f"{intent_id}: {len(records)} examples, "
        f"train {len(intent_train)}, validation {len(intent_validation)}, "
        f"test {len(intent_test)}"
    )

# Once membership is decided, shuffle the order within each split to interleave intents.
random = Random(42)
for records in (train, validation, test):
    random.shuffle(records)

# Use each split's name as the filename for its JSONL output.
splits = {"train": train, "validation": validation, "test": test}

for split_name, records in splits.items():
    output_path = output_dir / f"{split_name}.jsonl"

    # Replace the previous file and write one JSON object per line. Keep Czech
    # characters readable in UTF-8 by setting ensure_ascii=False.
    with output_path.open("w", encoding="utf-8") as file:
        for record in records:
            file.write(json.dumps(record, ensure_ascii=False) + "\n")

    print(f"{split_name}: {len(records)} examples -> {output_path}")

print(f"Total: {len(all_datasets)} examples")
