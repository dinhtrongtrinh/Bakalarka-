"""Convert the matching Google QAT checkpoints into quantized GGUF files."""
import argparse
import hashlib
import json
from pathlib import Path
import subprocess
import sys

from huggingface_hub import snapshot_download
from huggingface_hub.errors import GatedRepoError


current_dir = Path(__file__).resolve().parent


def sha256(path):
    digest = hashlib.sha256()
    with path.open("rb") as file:
        for chunk in iter(lambda: file.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def validate_gguf(path, quantization):
    # Validate GGUF metadata and tensor types.
    from gguf import GGUFReader, GGMLQuantizationType, LlamaFileType

    reader = GGUFReader(path)

    def field(name):
        entry = reader.get_field(name)
        if entry is None:
            raise ValueError(f"The GGUF file is missing metadata {name}.")
        return entry.contents()

    if field("general.architecture") != "gemma-embedding":
        raise ValueError("Expected an EmbeddingGemma 300M GGUF file.")
    expected_type = getattr(LlamaFileType, f"MOSTLY_{quantization}")
    if int(field("general.file_type")) != int(expected_type):
        raise ValueError("The GGUF output has a different quantization type than requested.")
    for layer in ("dense_2", "dense_3"):
        for direction in ("in", "out"):
            if int(field(f"gemma-embedding.{layer}_feat_{direction}")) <= 0:
                raise ValueError("The GGUF file is missing the complete Dense projections.")
    if int(field("gemma-embedding.dense_3_feat_out")) != 768:
        raise ValueError("The Dense projections must produce 768 dimensions.")
    target_tensor_type = getattr(GGMLQuantizationType, quantization)
    if not any(tensor.tensor_type == target_tensor_type for tensor in reader.tensors):
        raise ValueError("The GGUF file has no weights with the requested quantization type.")


def download_checkpoint(quantization):
    repo = f"google/embeddinggemma-300m-qat-{quantization.lower()}-unquantized"
    print(f"\nDownloading or checking {repo}", flush=True)
    try:
        checkpoint = Path(snapshot_download(
            repo_id=repo,
            cache_dir=str(current_dir.parent / "outputs" / ".model_cache" / "huggingface"),
            allow_patterns=["*.json", "*.safetensors", "*.model", "*.txt"],
        ))
    except GatedRepoError:
        raise SystemExit(
            f"Access to {repo} is required. Accept the terms at https://huggingface.co/{repo} "
            "and run hf auth login in the project environment."
        ) from None
    modules = json.loads((checkpoint / "modules.json").read_text(encoding="utf-8"))
    dense = [module for module in modules if module["type"].endswith(".Dense")]
    if len(dense) != 2:
        raise ValueError(f"Expected two Dense projections in {repo}.")
    for module in dense:
        for filename in ("config.json", "model.safetensors"):
            if not (checkpoint / module["path"] / filename).is_file():
                raise FileNotFoundError(f"Missing {module['path']}/{filename} in {repo}.")
    return repo, checkpoint


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--quantizations", nargs="+", choices=["Q8_0", "Q4_0"],
                        default=["Q8_0", "Q4_0"])
    parser.add_argument("--download-only", action="store_true")
    parser.add_argument("--llama-cpp-dir", type=Path)
    parser.add_argument("--quantizer", type=Path)
    args = parser.parse_args()
    if not args.download_only:
        if args.llama_cpp_dir is None or args.quantizer is None:
            parser.error("Conversion requires --llama-cpp-dir and --quantizer.")
        llama_dir = args.llama_cpp_dir.expanduser().resolve()
        quantizer = args.quantizer.expanduser().resolve()
        converter = llama_dir / "convert_hf_to_gguf.py"
        if not converter.is_file() or not quantizer.is_file():
            raise FileNotFoundError("The GGUF converter or llama-quantize binary is missing.")
        cpp_commit = subprocess.check_output(
            ["git", "-C", str(llama_dir), "rev-parse", "HEAD"], text=True,
        ).strip()

    for quantization in dict.fromkeys(args.quantizations):
        repo, checkpoint = download_checkpoint(quantization)
        if args.download_only:
            continue
        output_dir = current_dir.parent / "outputs" / "models"
        output_dir.mkdir(parents=True, exist_ok=True)
        model_path = output_dir / f"embeddinggemma-300m-qat-{quantization}.gguf"
        manifest_path = model_path.with_suffix(".json")
        settings = {
            "source_repo": repo,
            "source_revision": checkpoint.name,
            "llama_cpp_commit": cpp_commit,
            "quantization": quantization,
            "dense_modules": True,
            "conversion": "f32 -> llama-quantize --pure",
            "preparation_version": 1,
        }
        if model_path.is_file() and manifest_path.is_file():
            try:
                saved = json.loads(manifest_path.read_text(encoding="utf-8"))
                matches = (all(saved.get(key) == value for key, value in settings.items())
                           and saved.get("model_sha256") == sha256(model_path))
                if matches:
                    validate_gguf(model_path, quantization)
                    print("Reusing the model that matches the source and settings:", model_path)
                    continue
            except (OSError, ValueError, KeyError):
                pass

        # Create an FP32 intermediate from each variant's own QAT checkpoint.
        # FP32 avoids additional rounding before quantization.
        intermediate = output_dir / f"embeddinggemma-{quantization}.intermediate.gguf"
        temporary = model_path.with_suffix(".tmp.gguf")
        subprocess.run([
            sys.executable, str(converter), str(checkpoint),
            "--outfile", str(intermediate), "--outtype", "f32",
            "--sentence-transformers-dense-modules",
        ], check=True)
        subprocess.run([
            str(quantizer), "--pure", str(intermediate), str(temporary), quantization,
        ], check=True)
        validate_gguf(temporary, quantization)
        settings["model_sha256"] = sha256(temporary)
        temporary.replace(model_path)
        temporary_manifest = manifest_path.with_suffix(".tmp.json")
        temporary_manifest.write_text(json.dumps(settings, indent=2), encoding="utf-8")
        temporary_manifest.replace(manifest_path)
        intermediate.unlink()
        print("Prepared:", model_path, flush=True)


if __name__ == "__main__":
    main()
