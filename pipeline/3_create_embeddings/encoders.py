"""Adapters for the encoder backends used by the embedding stage."""

import numpy as np


class SentenceTransformerEncoder:
    def __init__(self, source, prompt, device, attention=None):
        from sentence_transformers import SentenceTransformer

        options = {}
        if attention:
            options["model_kwargs"] = {"attn_implementation": attention}
            options["config_kwargs"] = {"reference_compile": False}
        self.model = SentenceTransformer(source, device=device, **options)
        self.prompt = prompt

    def encode(self, texts, batch_size):
        return self.model.encode(
            texts,
            prompt=self.prompt,
            batch_size=batch_size,
            normalize_embeddings=True,
            convert_to_numpy=True,
        )

    def close(self):
        self.model = None


class GGUFEncoder:
    def __init__(self, source, prompt, quantization, gpu_layers):
        from llama_cpp import LLAMA_POOLING_TYPE_MEAN, Llama

        max_tokens = 2048
        self.model = Llama(
            model_path=source,
            embedding=True,
            pooling_type=LLAMA_POOLING_TYPE_MEAN,
            n_ctx=max_tokens,
            n_batch=max_tokens,
            n_ubatch=max_tokens,
            n_gpu_layers=gpu_layers,
            verbose=False,
        )
        self.prompt = prompt
        try:
            metadata = self.model.metadata
            expected_type = {"Q8_0": "7", "Q4_0": "2"}[quantization]
            if (
                metadata.get("general.architecture") != "gemma-embedding"
                or str(metadata.get("general.file_type")) != expected_type
            ):
                raise ValueError(f"Expected an EmbeddingGemma {quantization} GGUF file.")
            if any(
                int(metadata.get(f"gemma-embedding.{layer}_feat_{direction}", 0)) <= 0
                for layer in ("dense_2", "dense_3")
                for direction in ("in", "out")
            ):
                raise ValueError("The GGUF file is missing the SentenceTransformers Dense projections.")
        except (ValueError, KeyError, TypeError):
            self.close()
            raise

    def encode(self, texts, batch_size):
        batches = []
        for start in range(0, len(texts), batch_size):
            batch = [self.prompt + text for text in texts[start:start + batch_size]]
            vectors = np.asarray(self.model.embed(batch, normalize=True, truncate=True), dtype=np.float32)
            norms = np.linalg.norm(vectors, axis=1, keepdims=True)
            if np.any(norms == 0):
                raise ValueError("The GGUF encoder produced a zero vector.")
            batches.append(vectors / norms)
        return np.concatenate(batches, axis=0)

    def close(self):
        self.model.close()
