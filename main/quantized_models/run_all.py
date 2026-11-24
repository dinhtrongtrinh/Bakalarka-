"""k-NN -> logistická regrese -> MLP nad již hotovými embeddingy Gemmy."""
import argparse
from pathlib import Path
import subprocess
import sys


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--quantization", choices=["Q8_0", "Q4_0", "both"], default="Q8_0",
        help="Výchozí Q8_0; both spustí všechny tři klasifikátory pro obě varianty",
    )
    args = parser.parse_args()
    quantizations = ["Q8_0", "Q4_0"] if args.quantization == "both" else [args.quantization]
    current_dir = Path(__file__).resolve().parent
    scripts = ["train_knn.py", "train_logistic_regression.py", "train_mlp.py"]

    # Všechny požadované vstupy zkontrolujeme ještě před prvním trénováním.
    # Původní klasifikátory hodnotí validation; test se zde nepoužívá.
    missing = []
    for quantization in quantizations:
        variant = f"embeddinggemma_{quantization.lower()}"
        embeddings_dir = current_dir / "outputs" / "random" / variant
        for split in ("train", "validation"):
            path = embeddings_dir / f"{split}.npz"
            if not path.is_file():
                missing.append(str(path))
    if missing:
        raise SystemExit(
            "Nejdříve vytvoř embeddingy pomocí create_embeddings_random.py. Chybí:\n"
            + "\n".join(missing)
        )

    for quantization in quantizations:
        variant = f"embeddinggemma_{quantization.lower()}"
        for script in scripts:
            print(f"\nSpouštím {quantization}: {script}", flush=True)
            results_dir = current_dir / "results" / "random" / variant / Path(script).stem
            results_dir.mkdir(parents=True, exist_ok=True)
            log_path = results_dir / "run.log"

            # Stejný Python jako spouštěč. Výpis jde do terminálu i do logu;
            # další klasifikátor začne až po úspěšném dokončení předchozího.
            with log_path.open("w", encoding="utf-8") as log_file:
                with subprocess.Popen(
                    [sys.executable, "-u", str(current_dir / script),
                     "--quantization", quantization],
                    cwd=current_dir,
                    stdout=subprocess.PIPE,
                    stderr=subprocess.STDOUT,
                    text=True,
                    encoding="utf-8",
                    errors="replace",
                ) as process:
                    for line in process.stdout:
                        print(line, end="", flush=True)
                        log_file.write(line)
                        log_file.flush()
                    return_code = process.wait()
            if return_code != 0:
                raise SystemExit(f"{quantization}/{script} skončil chybou. Podrobnosti: {log_path}")

    print("\nHotovo. Všechny požadované klasifikátory dokončily běh.")


if __name__ == "__main__":
    main()
