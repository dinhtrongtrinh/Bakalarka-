"""Pomocník instalačního skriptu: přesné Google checkpointy -> QAT GGUF.

Nevytváří embeddingy, nenačítá datasety a netrénuje model.
"""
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
    # Čteme jen strukturu souboru. Nespouštíme model ani tvorbu embeddingů.
    from gguf import GGUFReader, GGMLQuantizationType, LlamaFileType

    reader = GGUFReader(path)

    def field(name):
        entry = reader.get_field(name)
        if entry is None:
            raise ValueError(f"V GGUF chybí metadata {name}")
        return entry.contents()

    if field("general.architecture") != "gemma-embedding":
        raise ValueError("Výstup není EmbeddingGemma 300m.")
    expected_type = getattr(LlamaFileType, f"MOSTLY_{quantization}")
    if int(field("general.file_type")) != int(expected_type):
        raise ValueError("Výstup má jinou kvantizaci, než jsme požadovali.")
    for layer in ("dense_2", "dense_3"):
        for direction in ("in", "out"):
            if int(field(f"gemma-embedding.{layer}_feat_{direction}")) <= 0:
                raise ValueError("GGUF postrádá úplné Dense projekce.")
    if int(field("gemma-embedding.dense_3_feat_out")) != 768:
        raise ValueError("Výstup Dense projekcí nemá požadovaných 768 rozměrů.")
    target_tensor_type = getattr(GGMLQuantizationType, quantization)
    if not any(tensor.tensor_type == target_tensor_type for tensor in reader.tensors):
        raise ValueError("GGUF neobsahuje žádné váhy požadovaného kvantizovaného typu.")


def download_checkpoint(quantization):
    repo = f"google/embeddinggemma-300m-qat-{quantization.lower()}-unquantized"
    print(f"\nStahuji/ověřuji {repo}", flush=True)
    try:
        checkpoint = Path(snapshot_download(
            repo_id=repo,
            cache_dir=str(current_dir / ".model_cache" / "huggingface"),
            allow_patterns=["*.json", "*.safetensors", "*.model", "*.txt"],
        ))
    except GatedRepoError:
        raise SystemExit(
            f"Chybí oprávnění k {repo}. Přijmi podmínky na https://huggingface.co/{repo} "
            "a použij hf auth login ve společném .venv."
        ) from None
    modules = json.loads((checkpoint / "modules.json").read_text(encoding="utf-8"))
    dense = [module for module in modules if module["type"].endswith(".Dense")]
    if len(dense) != 2:
        raise ValueError(f"{repo}: očekáváme obě Dense projekce.")
    for module in dense:
        for filename in ("config.json", "model.safetensors"):
            if not (checkpoint / module["path"] / filename).is_file():
                raise FileNotFoundError(f"Chybí {module['path']}/{filename} v {repo}")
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
            parser.error("Převod vyžaduje --llama-cpp-dir a --quantizer")
        llama_dir = args.llama_cpp_dir.expanduser().resolve()
        quantizer = args.quantizer.expanduser().resolve()
        converter = llama_dir / "convert_hf_to_gguf.py"
        if not converter.is_file() or not quantizer.is_file():
            raise FileNotFoundError("Chybí GGUF převodník nebo sestavený llama-quantize.")
        cpp_commit = subprocess.check_output(
            ["git", "-C", str(llama_dir), "rev-parse", "HEAD"], text=True,
        ).strip()

    for quantization in dict.fromkeys(args.quantizations):
        repo, checkpoint = download_checkpoint(quantization)
        if args.download_only:
            continue
        output_dir = current_dir / "models"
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
                    print("Hotový model odpovídá zdroji i nastavení, přeskakuji:", model_path)
                    continue
            except (OSError, ValueError, KeyError):
                pass

        # Každý typ má vlastní FP32 mezikrok ze svého QAT checkpointu.
        # FP32 zabraňuje dodatečnému zaokrouhlení před cílovou kvantizací.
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
        print("Připraveno:", model_path, flush=True)


if __name__ == "__main__":
    main()
