import json
from collections import defaultdict
from pathlib import Path

curr_dir = Path(__file__).resolve().parent


def encode_records(records, label_to_id):
    new_records = []
    for record in records:
        intent = record["intent_id"]
        label = label_to_id[intent]
        new_records.append({"text": record["text"], "label": label})

    return new_records


def write_jsonl(path, records):
    with path.open("w", encoding="utf-8") as file:
        for record in records:
            file.write(json.dumps(record, ensure_ascii=False) + "\n")


# Trénovací sada a společná mapa tříd
train_datasets_dir = curr_dir.parents[1] / "split_datasets" / "random" / "train.jsonl"

with open(train_datasets_dir, "r", encoding="utf-8") as file:
    train_datasets = [json.loads(line) for line in file if line.strip()]

records_by_intent = defaultdict(list)
for record in train_datasets:
    records_by_intent[record["intent_id"]].append(record)

if "oos" not in records_by_intent:
    raise ValueError("V trénovacím datasetu chybí příklady třídy oos.")

sorted_intents = sorted(records_by_intent)
label_to_id = {}
for label_id, intent in enumerate(sorted_intents):
    label_to_id[intent] = label_id

encoded_train = encode_records(train_datasets, label_to_id)

# Validace používá stejnou mapu tříd jako trénink.
val_datasets_dir = curr_dir.parents[1] / "split_datasets" / "random" / "validation.jsonl"

with open(val_datasets_dir, "r", encoding="utf-8") as file:
    val_datasets = [json.loads(line) for line in file if line.strip()]

encoded_val = encode_records(val_datasets, label_to_id)

output_dir = curr_dir / "datasets"
output_dir.mkdir(parents=True, exist_ok=True)
write_jsonl(output_dir / "train.jsonl", encoded_train)
write_jsonl(output_dir / "validation.jsonl", encoded_val)

with (output_dir / "label_to_id.json").open("w", encoding="utf-8") as file:
    json.dump(label_to_id, file, ensure_ascii=False, indent=2)
    file.write("\n")

