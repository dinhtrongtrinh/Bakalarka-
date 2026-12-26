# Create embeddings

This stage prepares encoders and turns the labeled splits into vectors. A split archive contains `embeddings` (768-dimensional vectors), `texts`, and `labels` in the same row order as the corresponding JSONL file.

| File or directory | Purpose |
|---|---|
| [create_embeddings.py](create_embeddings.py) | Checks saved archives by default. With `--encode`, runs inference using a prepared model. |
| [encoders.py](encoders.py) | Implements the SentenceTransformers and GGUF backends. |
| [models.toml](models.toml) | Specifies the checkpoint, backend, and prompt for each variant. |
| [fine_tuning/](fine_tuning/) | Prepares training data and fine-tunes the current random split with triplet loss or cross-entropy. |
| [quantization/](quantization/) | Converts the corresponding Google QAT checkpoints to GGUF or packs and unpacks NVFP4 weights from a fine-tuned encoder. |
| `outputs/models/` | The destination for newly prepared local models. The GGUF configurations can also use the existing files under `main/quantized_models/models/`. |

## Imported embeddings

The local `outputs/embeddings/legacy_50_oos/` directory contains the 35 NPZ files copied from `main/`. It uses the original [data splits](../../main/split_datasets) with 50 OOS examples.

| Archive path under `legacy_50_oos/` | Contents |
|---|---|
| `random/<model>/` | Train, validation, and test embeddings for EmbeddingGemma, ModernBERT, triplet loss, cross-entropy, and Q8_0. |
| `by_generator/eval_<generator>/<model>/` | Train, validation, and test embeddings for EmbeddingGemma and ModernBERT in each of the three held-out-generator runs. |
| `by_generator/_sentence_cache/<model>/` | The two original `sentence_embeddings.npz` caches. They contain texts and vectors and have no split labels. |

The [current splits](../2_split_dataset/) include 200 OOS examples. Their future embeddings go under `outputs/embeddings/current/`. Q4_0 and NVFP4 had no saved NPZ embeddings to import. Generated artifacts under `outputs/` are Git-ignored.

From the repository root, check an imported model against the original split:

```bash
.venv/bin/python pipeline/3_create_embeddings/create_embeddings.py \
  --dataset-version legacy_50_oos --split random --model embeddinggemma
```

## Preparing new models

Fine-tuned models in this stage are tied to the current random split. `fine_tuning/prepare_training_data.py` takes `triplet` or `cross_entropy` and writes the matching train and validation files. Run `train_triplet.py` or `train_cross_entropy.py` separately to prepare a new encoder. These scripts require the project's Unsloth setup.

For GGUF conversion, `quantization/quantize_gguf.py` accepts the existing llama.cpp source directory and the built quantizer through `--llama-cpp-dir` and `--quantizer`. For NVFP4, `quantization/quantize_nvfp4.py pack` takes the new triplet checkpoint by default. Its `unpack` command requires an output directory. Set that directory to `pipeline/3_create_embeddings/outputs/models/embeddinggemma_triplet_nvfp4_decoded` for the CPU inference configuration in `models.toml`.
