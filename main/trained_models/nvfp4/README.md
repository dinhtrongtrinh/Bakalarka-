# EmbeddingGemma triplet-loss checkpoint in NVFP4

The packed checkpoint is in `outputs/embeddinggemma_triplet_nvfp4/`. Its source is
`../triplet_loss_3_sentences/outputs/embeddinggemma_random_5ep/merged_model/`,
the fine-tuned EmbeddingGemma checkpoint with its LoRA updates already merged.
I selected it using the repository's [random-split results](../../../README.md#results-on-the-shared-random-test-split),
where it had the higher test macro-F1 of the two fine-tuned encoders with
logistic regression.

## What was quantized

The export packs 171 two-dimensional weights, including the token embedding
table, all attention and MLP projections, and both SentenceTransformers Dense
projections. One-dimensional normalization weights retain their original FP32
values. The tokenizer, model configuration, and pooling and normalization
modules are copied from the original checkpoint.

Each row of each packed weight matrix is split along its input dimension
into blocks of 16 values. Each value is rounded to an E2M1 value and stored in
four bits, with the first value in the low nibble. A block stores one E4M3
scale and the tensor stores one FP32 scale. The code computes the global
scale as the tensor's maximum absolute weight divided by 6 × 448. The FP8
scale for each block comes from the block's maximum absolute weight divided
by 6 and by the global scale. The decoder multiplies each unpacked E2M1 value
by both stored scales. This is post-training, weight-only quantization and
does not require activation calibration.

The Safetensors files use this project's own layout. Use the included decoder
to obtain a standard SentenceTransformers checkpoint for inference. The
evaluation runs with dequantized FP32 weights on CPU. It measures compression
on disk and quality after the round trip. Native NVIDIA execution, latency,
and runtime memory savings were not measured.

## Reproduce

Run from the repository root with the project's Python environment. The
pack command expects the merged checkpoint. The evaluation also reads the
original experiment's validation hyperparameter CSV.

```bash
.venv/bin/python main/trained_models/nvfp4/quantize.py pack
.venv/bin/python main/trained_models/nvfp4/quantize.py unpack \
  --output /tmp/embeddinggemma_triplet_nvfp4_decoded
.venv/bin/python main/trained_models/nvfp4/evaluate.py
```

The converter requires a new output directory. Set `--output` to another path
to repeat the export. The evaluator writes [results.json](results.json).
It computes both sets of test embeddings on CPU with the same prompt and
uses the same fixed logistic regression for both. The classifier is fitted
once on freshly computed FP32 train embeddings with the C selected on the
validation split.

## Results on the 288-example random test split

| Metric | FP32 reference | NVFP4 weights |
|---|---:|---:|
| Weight files on disk | 1,230.4 MB | 173.4 MB |
| Accuracy | 76.74% | 75.69% |
| Macro-F1 | 76.42% | 75.77% |

The weight files are 85.9% smaller. The two versions agreed on 85.76% of
the predictions, and the mean cosine similarity between paired test
embeddings was 0.8946. The FP32 scores here come from a fresh CPU run
with a refitted classifier.

- [NVIDIA Transformer Engine — NVFP4 data format and scale computation](https://docs.nvidia.com/deeplearning/transformer-engine-releases/release-2.19/features/low_precision_training/nvfp4/nvfp4.html)
- [NVIDIA Model Optimizer — unified Hugging Face checkpoint layout](https://github.com/NVIDIA/Model-Optimizer/blob/main/docs/source/deployment/3_unified_hf.rst)
