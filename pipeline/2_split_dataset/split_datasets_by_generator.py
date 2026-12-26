"""Create train, validation, and test splits for each held-out generator."""

# Use JSON for the records, defaultdict for grouping, and Random for the final shuffle.
import json
from collections import defaultdict
from pathlib import Path
from random import Random

# Use scikit-learn to divide OOS examples and examples from the held-out generator.
from sklearn.model_selection import train_test_split


# Resolve input and output paths from this script's location.
curr_dir = Path(__file__).resolve().parent
datasets_dir = curr_dir.parent / "1_create_dataset" / "raw"
output_dir = curr_dir / "by_generator"

# Map each generator name to its input file so the experiment can hold it out by name.
dataset_paths = {
    "openai": datasets_dir / "dataset_openai_gpt-4o-mini.jsonl",
    "gemini": datasets_dir / "dataset_gemini_gemini-3.8-flash.jsonl",
    "claude": datasets_dir / "dataset_claude_claude-haiku-5-5.jsonl",
}

# Keep provider datasets separate and take OOS examples from the dedicated dataset.
datasets_by_generator = {}
for generator, dataset_path in dataset_paths.items():
    # Read one dictionary per non-blank JSONL line.
    with dataset_path.open(encoding="utf-8") as file:
        records = [json.loads(line) for line in file if line.strip()]
    # Use only in-scope records here. OOS comes from the dedicated file below.
    records = [record for record in records if record["intent_id"] != "oos"]
    if not records:
        raise ValueError(f"The dataset for {generator} has no in-scope examples.")
    datasets_by_generator[generator] = records

# Load the shared OOS examples once, before running the three experiments.
with (datasets_dir / "dataset_OOS.jsonl").open(encoding="utf-8") as file:
    oos_records = [json.loads(line) for line in file if line.strip()]

# Require enough OOS examples for three non-empty splits and verify the label.
if len(oos_records) < 3:
    raise ValueError("The OOS dataset must contain at least three examples.")
if any(record["intent_id"] != "oos" for record in oos_records):
    raise ValueError("All OOS examples must have intent_id='oos'.")

# Divide the OOS dataset into thirds and share the same OOS splits across runs.
# The first split keeps about one third for training. The second divides the
# remaining two thirds between validation and test.
oos_train, oos_remaining = train_test_split(
    oos_records, test_size=2 / 3, shuffle=True, random_state=42
)
oos_validation, oos_test = train_test_split(
    oos_remaining, test_size=0.50, shuffle=True, random_state=42
)

# Hold each provider out of training in turn.
for evaluation_generator, evaluation_records in datasets_by_generator.items():
    # For example, holding out Claude means training on OpenAI and Gemini.
    train_generators = [
        generator for generator in datasets_by_generator
        if generator != evaluation_generator
    ]

    # Start new lists for this experiment and pool the two training generators.
    train = []
    validation = []
    test = []
    for generator in train_generators:
        train.extend(datasets_by_generator[generator])

    # Group held-out examples by intent so each class can appear in both evaluation splits.
    records_by_intent = defaultdict(list)
    for record in evaluation_records:
        records_by_intent[record["intent_id"]].append(record)

    # Compare intent IDs to ensure the classifier has seen every evaluated class in training.
    train_intents = {record["intent_id"] for record in train}
    if train_intents != set(records_by_intent):
        raise ValueError(f"The training and held-out datasets have different intents for {evaluation_generator}.")

    # Each held-out intent needs at least one example for validation and one for test.
    for intent_id, records in sorted(records_by_intent.items()):
        if len(records) < 2:
            raise ValueError(f"{evaluation_generator}: intent {intent_id} has fewer than two examples.")
        intent_validation, intent_test = train_test_split(
            records, test_size=0.50, shuffle=True, random_state=42
        )
        validation.extend(intent_validation)
        test.extend(intent_test)

    # Add the same OOS subsets to every experiment so this part stays comparable.
    train.extend(oos_train)
    validation.extend(oos_validation)
    test.extend(oos_test)
    splits = {"train": train, "validation": validation, "test": test}

    # Ignore case and surrounding whitespace when looking for shared text. An
    # intersection between two sets of texts means an example appears in both splits.
    texts_by_split = {
        name: {record["text"].strip().casefold() for record in records}
        for name, records in splits.items()
    }
    for left, right in (("train", "validation"), ("train", "test"), ("validation", "test")):
        if texts_by_split[left] & texts_by_split[right]:
            raise ValueError(f"eval_{evaluation_generator}: duplicate texts in {left} and {right}.")

    # Name the output folder after the generator that supplied validation and test.
    experiment_dir = output_dir / f"eval_{evaluation_generator}"
    experiment_dir.mkdir(parents=True, exist_ok=True)
    print(f"\neval_{evaluation_generator}: train = {' + '.join(train_generators)}")

    # Shuffle each split and replace the previous output.
    random = Random(42)
    # Shuffle the order within each split, then write one UTF-8 JSON object per line.
    for split_name, records in splits.items():
        random.shuffle(records)
        output_path = experiment_dir / f"{split_name}.jsonl"
        with output_path.open("w", encoding="utf-8") as file:
            for record in records:
                file.write(json.dumps(record, ensure_ascii=False) + "\n")
        # Log the OOS count separately from the total for this split.
        oos_count = sum(record["intent_id"] == "oos" for record in records)
        print(f"{split_name}: {len(records)} examples, including {oos_count} OOS -> {output_path}")

    # Record which generators were used, the seed, and the total and OOS counts.
    # The validation fraction applies to examples from the held-out generator.
    summary = {
        "train_generators": train_generators,
        "evaluation_generator": evaluation_generator,
        "random_state": 42,
        "validation_fraction_of_evaluation_generator": 0.5,
        "counts": {name: len(records) for name, records in splits.items()},
        "oos_counts": {"train": len(oos_train), "validation": len(oos_validation), "test": len(oos_test)},
    }
    with (experiment_dir / "split_summary.json").open("w", encoding="utf-8") as file:
        json.dump(summary, file, ensure_ascii=False, indent=2)
        file.write("\n")
