# Split the Czech intent dataset

This stage reads the [raw labeled messages](../1_create_dataset/raw) and writes train, validation, and test files as JSONL. Both split methods use seed 42. The OOS examples come from the dedicated CS SQuAD dataset.

| Script | Split method | Output |
|---|---|---|
| `split_datasets_random.py` | Stratifies by intent, including OOS, with a target ratio of 70% train, 15% validation, and 15% test before per-class rounding. | [random/](random/) |
| `split_datasets_by_generator.py` | Uses two generators for training and splits the held-out generator equally between validation and test, separately for each intent. All three runs reuse the same OOS split. | [by_generator/](by_generator/) |

| Split method | Train | Validation | Test |
|---|---:|---:|---:|
| Random | 1,316 (140 OOS) | 254 (30 OOS) | 310 (30 OOS) |
| Held-out generator, per run | 1,186 (66 OOS) | 347 (67 OOS) | 347 (67 OOS) |

Run either command from the repository root using the existing Python environment. Each command replaces the output files for its split method.

```bash
.venv/bin/python pipeline/2_split_dataset/split_datasets_random.py
.venv/bin/python pipeline/2_split_dataset/split_datasets_by_generator.py
```
