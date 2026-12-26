"""Pack EmbeddingGemma weights as NVFP4 or reconstruct a CPU reference checkpoint."""

import argparse
import json
import shutil
from pathlib import Path
from tempfile import TemporaryDirectory

import torch
from safetensors.torch import load_file, save_file


HERE = Path(__file__).resolve().parent
SOURCE = HERE.parent / "triplet_loss_3_sentences/outputs/embeddinggemma_random_5ep/merged_model"
PACKED = HERE / "outputs/embeddinggemma_triplet_nvfp4"
WEIGHT_FILES = (
    "model.safetensors",
    "2_Dense/model.safetensors",
    "3_Dense/model.safetensors",
)
FORMAT = "embeddinggemma-nvfp4-v1"
BLOCK_SIZE = 16
FP4_MAX = 6.0
FP8_MAX = 448.0
FP4_MAGNITUDES = (0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0)
ROW_CHUNK = 2048


def pack_nvfp4(weight):
    rows, columns = weight.shape
    if columns % BLOCK_SIZE:
        raise ValueError(f"Expected a multiple of {BLOCK_SIZE} columns, got {columns}")

    amax = weight.abs().amax().float()
    if not torch.isfinite(amax):
        raise ValueError("NVFP4 requires finite weights")
    global_scale = amax / (FP4_MAX * FP8_MAX)
    if global_scale == 0:
        global_scale = torch.ones_like(global_scale)

    packed = torch.empty((rows, columns // 2), dtype=torch.uint8)
    block_scales = torch.empty((rows, columns // BLOCK_SIZE), dtype=torch.float8_e4m3fn)
    levels = torch.tensor(FP4_MAGNITUDES)
    midpoints = (levels[:-1] + levels[1:]) / 2

    for start in range(0, rows, ROW_CHUNK):
        end = min(start + ROW_CHUNK, rows)
        blocks = weight[start:end].float().reshape(end - start, -1, BLOCK_SIZE)
        scales = blocks.abs().amax(dim=-1) / (FP4_MAX * global_scale)
        scales = scales.clamp(max=FP8_MAX).to(torch.float8_e4m3fn)
        block_scales[start:end] = scales
        effective_scale = scales.float().unsqueeze(-1) * global_scale
        denominator = torch.where(effective_scale > 0, effective_scale, 1.0)
        magnitudes = torch.where(effective_scale > 0, blocks.abs() / denominator, 0.0)

        # Nearest E2M1 value. At a midpoint, choose the code with an even low bit.
        codes = torch.bucketize(magnitudes, midpoints, out_int32=True)
        codes += ((magnitudes == midpoints[codes.clamp(max=6).long()]) & (codes % 2 == 1))
        codes = codes.to(torch.uint8) | (torch.signbit(blocks).to(torch.uint8) << 3)
        codes = codes.reshape(end - start, columns)
        packed[start:end] = codes[:, 0::2] | (codes[:, 1::2] << 4)

    return packed, block_scales, global_scale


def unpack_nvfp4(packed, block_scales, global_scale, dtype):
    rows, packed_columns = packed.shape
    if packed_columns != block_scales.shape[1] * (BLOCK_SIZE // 2):
        raise ValueError("Packed weights and block scales have incompatible shapes")
    weight = torch.empty((rows, packed_columns * 2), dtype=dtype)
    values = torch.tensor(FP4_MAGNITUDES + tuple(-x for x in FP4_MAGNITUDES))

    for start in range(0, rows, ROW_CHUNK):
        end = min(start + ROW_CHUNK, rows)
        chunk = packed[start:end]
        scales = block_scales[start:end].float().unsqueeze(-1) * global_scale
        low = values[(chunk & 15).long()].reshape(end - start, -1, BLOCK_SIZE // 2)
        high = values[(chunk >> 4).long()].reshape_as(low)
        weight[start:end, 0::2] = (low * scales).reshape(end - start, packed_columns)
        weight[start:end, 1::2] = (high * scales).reshape(end - start, packed_columns)
    return weight


def convert(source, destination, *, decode=False):
    """Write all weights and the SentenceTransformers configuration to a new directory."""
    if destination.exists():
        raise FileExistsError(destination)
    if decode:
        manifest = json.loads((source / "nvfp4_config.json").read_text())
        if manifest["format"] != FORMAT:
            raise ValueError(f"Unsupported checkpoint format: {manifest['format']}")
    else:
        manifest = {"format": FORMAT, "block_size": BLOCK_SIZE, "tensors": {}}

    destination.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=destination.parent) as temp:
        staging = Path(temp) / "model"
        shutil.copytree(
            source,
            staging,
            ignore=shutil.ignore_patterns("*.safetensors", "nvfp4_config.json"),
        )
        for filename in WEIGHT_FILES:
            weights = load_file(source / filename)
            output = {}
            if decode:
                for name, dtype in manifest["tensors"][filename].items():
                    output[name] = unpack_nvfp4(
                        weights.pop(name),
                        weights.pop(f"{name}.nvfp4_block_scale"),
                        weights.pop(f"{name}.nvfp4_global_scale"),
                        getattr(torch, dtype),
                    )
                output.update(weights)
            else:
                manifest["tensors"][filename] = {}
                for name, weight in weights.items():
                    if weight.ndim == 2 and name.endswith(".weight"):
                        packed, block_scales, global_scale = pack_nvfp4(weight)
                        output[name] = packed
                        output[f"{name}.nvfp4_block_scale"] = block_scales
                        output[f"{name}.nvfp4_global_scale"] = global_scale
                        manifest["tensors"][filename][name] = str(weight.dtype).split(".")[1]
                    else:
                        output[name] = weight
            save_file(output, staging / filename, metadata={"format": "pt"} if decode else None)
            print(f"Written {filename}", flush=True)

        if not decode:
            (staging / "nvfp4_config.json").write_text(json.dumps(manifest, indent=2) + "\n")
        staging.rename(destination)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--threads", type=int, default=8)
    commands = parser.add_subparsers(dest="command", required=True)
    for command, default_source in (("pack", SOURCE), ("unpack", PACKED)):
        subparser = commands.add_parser(command)
        subparser.add_argument("--source", type=Path, default=default_source)
        subparser.add_argument("--output", type=Path, required=command == "unpack", default=PACKED)
    args = parser.parse_args()
    torch.set_num_threads(args.threads)
    convert(args.source, args.output, decode=args.command == "unpack")


if __name__ == "__main__":
    main()
