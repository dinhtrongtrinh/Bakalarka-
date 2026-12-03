import json
from collections import defaultdict
from pathlib import Path
import random

curr_dir = Path(__file__).resolve().parent

# Připravíme společnou výstupní složku pro train i validation.
# open(..., "w") vytvoří soubor, ale chybějící složku samo nevytvoří.
output_dir = curr_dir / "datasets_triplets"
output_dir.mkdir(parents=True, exist_ok=True)

def iter_all_triplets(records_by_intent, train_datasets):
    for intent_name, records in records_by_intent.items():
        if intent_name == "oos" or len(records) < 2:
            continue

        negative_candidates = [
            record["text"]
            for record in train_datasets
            if record["intent_id"] != intent_name
        ]

        for anchor_index, anchor_record in enumerate(records):
            for positive_index, positive_record in enumerate(records):
                if anchor_index == positive_index:
                    continue

                for negative in negative_candidates:
                    yield {
                        "anchor": anchor_record["text"],
                        "positive": positive_record["text"],
                        "negative": negative,
                    }
#priprava train datasetu 
train_datasets_dir = curr_dir.parents[1] / "split_datasets" / "random" / "train.jsonl"

#nacteni datasetu train
with open(train_datasets_dir, "r", encoding="utf-8") as file:
    train_datasets = [json.loads(line) for line in file if line.strip()]

records_by_intent = defaultdict(list)
for record in train_datasets:
    records_by_intent[record["intent_id"]].append(record)

output_path_train = output_dir / "train_triplets.jsonl"
triplets = iter_all_triplets(records_by_intent, train_datasets)

with output_path_train.open("w", encoding="utf-8") as file:
    for triplet in triplets:
        file.write(json.dumps(triplet, ensure_ascii=False) + "\n")

print("Soubor:", output_path_train)


#priprava val datasetu 
val_datasets_dir = curr_dir.parents[1] / "split_datasets" / "random" / "validation.jsonl"

#nacteni datasetu
with open(val_datasets_dir, "r", encoding="utf-8") as file:
    val_datasets = [json.loads(line) for line in file if line.strip()]

records_by_intent = defaultdict(list)
for record in val_datasets:
    records_by_intent[record["intent_id"]].append(record)

# Cesta k výstupnímu souboru.
output_path_val = output_dir / "val_triplets.jsonl"

triplets = iter_all_triplets(records_by_intent,val_datasets)

# Každou trojici uložíme jako jeden JSON objekt na samostatný řádek.
with open(output_path_val, "w", encoding="utf-8") as file:
    for triplet in triplets:
        json_text = json.dumps(triplet, ensure_ascii=False)
        file.write(json_text + "\n")

print("Soubor:", output_path_val)



    