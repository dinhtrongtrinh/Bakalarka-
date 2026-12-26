# Create the Czech intent dataset

This is the first stage of the pipeline. It produces labeled Czech customer messages and out-of-scope (OOS) examples as JSONL files in `raw/`.

| File | Purpose |
|---|---|
| `intents_tree.py` | Defines the Alza intent taxonomy with stable IDs and Czech titles and descriptions. |
| `generate_dataset.py` | Generates Czech messages with an OpenAI-compatible provider and validates length, style, and duplicates before writing each dataset. |
| `oos_scraper.py` | Selects 200 Czech questions from CS SQuAD and assigns the `oos` label. |
| `config.example.py` | Provides the generator settings and environment variable names for API credentials. |
| `raw/` | Contains 1,680 labeled synthetic messages from Claude, Gemini, and OpenAI across 56 intents, plus 200 OOS questions. |

Each generated record has `text`, `intent_id`, `main_intent`, `provider`, and `model`. OOS records contain the first three fields.

The included provider files cover the 56 customer intents. The generator processes every leaf in the current taxonomy, including its `oos` leaf, so a fresh provider run also produces synthetic OOS records. The CS SQuAD export writes its OOS records to a separate file.

## Run from the repository root

Set up the Python environment with `bash setup_venv.sh` if needed. If `config.py` is missing, copy the example and select a provider in the local copy. Supply the selected provider's API key as an environment variable or in the Git-ignored local configuration.

```bash
cp -n pipeline/1_create_dataset/config.example.py pipeline/1_create_dataset/config.py
.venv/bin/python pipeline/1_create_dataset/generate_dataset.py
.venv/bin/python pipeline/1_create_dataset/oos_scraper.py
```

By default, the generator can replace an existing dataset for the selected provider and model. Set `OVERWRITE = False` in `config.py` to protect existing outputs. The OOS script rewrites `raw/dataset_OOS.jsonl`. Use the included JSONL files directly to work with the current dataset.
