#!/usr/bin/env bash
# Příprava prostředí a modelů. Embeddingy ani klasifikátory NESPOUŠTÍ.
# Spuštění z kořene projektu: bash main/quantized_models/setup_embeddinggemma.sh
set -euo pipefail

script_dir="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
project_dir="$(cd -- "$script_dir/../.." && pwd)"
venv_dir="$project_dir/.venv"
cache_dir="$script_dir/.model_cache"
binding_dir="$cache_dir/llama-cpp-python"
llama_dir="$binding_dir/vendor/llama.cpp"
cuda_mode=OFF
quantization=both
build_jobs="${BUILD_JOBS:-4}"

while [[ $# -gt 0 ]]; do
    case "$1" in
        --cuda) cuda_mode=ON; shift ;;
        --quantization)
            if [[ $# -lt 2 ]]; then
                echo "Za --quantization musí následovat Q8_0, Q4_0 nebo both." >&2
                exit 1
            fi
            quantization="$2"
            shift 2
            ;;
        -h|--help)
            echo "Použití: bash $0 [--cuda] [--quantization Q8_0|Q4_0|both]"
            echo "Výchozí: CPU a oba modely. BUILD_JOBS určuje počet kompilačních vláken (výchozí 4)."
            exit 0
            ;;
        *) echo "Neznámá volba: $1" >&2; exit 1 ;;
    esac
done
case "$quantization" in
    both) quantizations=(Q8_0 Q4_0) ;;
    Q8_0|Q4_0) quantizations=("$quantization") ;;
    *) echo "Neplatná kvantizace: $quantization" >&2; exit 1 ;;
esac
if [[ ! "$build_jobs" =~ ^[1-9][0-9]*$ ]]; then
    echo "BUILD_JOBS musí být kladné celé číslo." >&2
    exit 1
fi

# Tyto systémové nástroje nelze instalovat pomocí Pythonu. Nic neinstalujeme
# přes sudo automaticky; na běžném Ubuntu už je obvykle máš pro C/C++ vývoj.
for required_command in uv git cc c++; do
    if ! command -v "$required_command" >/dev/null 2>&1; then
        echo "Chybí $required_command." >&2
        echo "Pro Git a kompilátory na Ubuntu: sudo apt install git build-essential" >&2
        echo "uv je stejný správce prostředí jako v projektovém setup_venv.sh." >&2
        exit 1
    fi
done
if [[ "$cuda_mode" == ON ]] && ! command -v nvcc >/dev/null 2>&1; then
    echo "--cuda vyžaduje CUDA Toolkit s příkazem nvcc. Samotný ovladač ani PyTorch nestačí." >&2
    echo "Bez CUDA Toolkitu spusť skript bez --cuda; připraví funkční CPU variantu." >&2
    exit 1
fi

# 1. Použijeme existující společné prostředí; pokud není, vytvoříme ho.
if [[ ! -f "$venv_dir/pyvenv.cfg" ]]; then
    uv venv --python 3.11 "$venv_dir"
fi
python_bin="$venv_dir/bin/python"
export PATH="$venv_dir/bin:$PATH"
export CMAKE_BUILD_PARALLEL_LEVEL="$build_jobs"
mkdir -p "$cache_dir"

echo "[1/5] Instaluji Python závislosti a lokální sestavovací nástroje."
uv pip install --python "$python_bin" numpy huggingface-hub cmake ninja \
    'scikit-learn>=1.5,<2' matplotlib

# 2. Přihlášení je interaktivní, token nezapisujeme do zdrojových souborů.
echo "[2/5] Připravuji přístup a stahuji zvolené Google QAT checkpointy."
echo "Před stažením musíš přijmout podmínky na stránkách vybraných modelů:"
for quant in "${quantizations[@]}"; do
    echo "https://huggingface.co/google/embeddinggemma-300m-qat-${quant,,}-unquantized"
done
if ! "$python_bin" -c 'from huggingface_hub import get_token; import sys; sys.exit(0 if get_token() else 1)'; then
    echo "Není dostupný HF token. Přihlas se tokenem s oprávněním číst tyto modely."
    hf auth login
fi
"$python_bin" "$script_dir/prepare_embeddinggemma.py" \
    --download-only --quantizations "${quantizations[@]}"

# 3. Python binding má llama.cpp jako připnutý git submodul. Použijeme právě
# tento submodul pro převod i kvantizaci, místo druhé nezávislé instalace.
echo "[3/5] Připravuji llama-cpp-python a jeho llama.cpp."
if [[ ! -d "$binding_dir/.git" ]]; then
    git clone --depth 1 --recurse-submodules --shallow-submodules \
        https://github.com/abetlen/llama-cpp-python.git "$binding_dir"
else
    # Opakovaný běh ponechá stejnou verzi; neprovádí automatický git pull.
    git -C "$binding_dir" submodule update --init --recursive --depth 1
fi
converter="$llama_dir/convert_hf_to_gguf.py"
if [[ ! -f "$converter" ]] || ! grep -q -- '--sentence-transformers-dense-modules' "$converter"; then
    echo "Přibalený llama.cpp nepodporuje převod Dense projekcí EmbeddingGemmy." >&2
    echo "Je potřeba novější kompatibilní verze llama-cpp-python a jeho submodulu." >&2
    exit 1
fi
converter_requirements="$llama_dir/requirements/requirements-convert_hf_to_gguf.txt"
if [[ ! -f "$converter_requirements" ]]; then
    converter_requirements="$llama_dir/requirements.txt"
fi
uv pip install --python "$python_bin" -r "$converter_requirements" "$llama_dir/gguf-py"

# Sestavení Python bindingu je oddělené od sestavení CLI nástroje níže.
# --reinstall-package vynutí změnu CPU/CUDA varianty i při stejné verzi balíčku.
CMAKE_ARGS="-DGGML_CUDA=$cuda_mode -DGGML_METAL=OFF -DGGML_BLAS=OFF" \
    uv pip install --python "$python_bin" --reinstall-package llama-cpp-python "$binding_dir"

echo "[4/5] Sestavuji nástroj llama-quantize (kvantizace vah probíhá na CPU)."
cmake -S "$llama_dir" -B "$cache_dir/quantizer-build" -G Ninja \
    -DCMAKE_BUILD_TYPE=Release -DGGML_CUDA=OFF -DGGML_METAL=OFF \
    -DGGML_BLAS=OFF -DLLAMA_CURL=OFF -DLLAMA_BUILD_TESTS=OFF \
    -DLLAMA_BUILD_EXAMPLES=OFF -DLLAMA_BUILD_TOOLS=ON
cmake --build "$cache_dir/quantizer-build" --target llama-quantize --parallel "$build_jobs"

# 4. Pro Q8_0 a Q4_0 vždy použijeme jejich vlastní QAT checkpoint.
echo "[5/5] Převádím a kvantizuji modely včetně obou Dense projekcí."
"$python_bin" "$script_dir/prepare_embeddinggemma.py" \
    --llama-cpp-dir "$llama_dir" \
    --quantizer "$cache_dir/quantizer-build/bin/llama-quantize" \
    --quantizations "${quantizations[@]}"

echo "Hotovo. Prostředí a modely jsou připravené. Embeddingy nebyly spuštěny."
echo "Pro spuštění embeddingů z libovolné složky:"
for quant in "${quantizations[@]}"; do
    model_path="$script_dir/models/embeddinggemma-300m-qat-$quant.gguf"
    printf '%q ' "$python_bin" "$script_dir/create_embeddings_random.py" \
        --quantization "$quant" --model-path "$model_path"
    if [[ "$cuda_mode" == ON ]]; then
        printf '%s' ' --n-gpu-layers -1'
    fi
    printf '\n'
done
