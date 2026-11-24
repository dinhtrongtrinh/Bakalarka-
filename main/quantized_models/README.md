# Příprava kvantizované EmbeddingGemmy

Z kořene projektu spusť:

```bash
bash main/quantized_models/setup_embeddinggemma.sh
```

Skript připraví **oba modely, Q8_0 i Q4_0**, a společné projektové `.venv`.
Instaluje závislosti, stáhne Google QAT checkpointy, sestaví potřebné nástroje
a vytvoří skutečně kvantizované GGUF soubory. Dataset ani embeddingy nespouští.

Na počítači musí být `uv`, Git a C/C++ kompilátory. Na Ubuntu lze chybějící
systémové nástroje doplnit příkazem `sudo apt install git build-essential`.
CMake a Ninja se instalují skriptem do `.venv`, bez systémové instalace.
Stažení vah a Python závislostí a sestavení nástrojů vyžaduje internet,
volné místo na disku a může chvíli trvat.

## Přístup na Hugging Face

Přijmi podmínky u checkpointů, které chceš stáhnout:

- [Google EmbeddingGemma QAT Q8_0](https://huggingface.co/google/embeddinggemma-300m-qat-q8_0-unquantized)
- [Google EmbeddingGemma QAT Q4_0](https://huggingface.co/google/embeddinggemma-300m-qat-q4_0-unquantized)

Skript používá přihlášení z Hugging Face nebo proměnnou `HF_TOKEN`.
Pokud token nemáš uložený, spustí interaktivní `hf auth login`.
Token musí mít přístup ke zvoleným modelům; nezapisuj jej do souborů projektu.
Při chybě oprávnění se skript zastaví a vypíše postup.

## Co dělají jednotlivé soubory

| Soubor | Úloha |
|---|---|
| `setup_embeddinggemma.sh` | prostředí, přihlášení, stažení zdrojových nástrojů, jejich sestavení a spuštění přípravy modelů |
| `prepare_embeddinggemma.py` | stažení přesných Google checkpointů, převod včetně Dense projekcí, kvantizace a kontrola struktury GGUF |
| `create_embeddings_random.py` | samostatné generování embeddingů z hotového GGUF pro existující random split |

QAT checkpointy ještě nejsou komprimované modely. Příprava každého modelu má
tři části: stáhnout jeho vlastní QAT checkpoint, převést ho do FP32 GGUF
včetně obou projekčních vrstev a následně použít `llama-quantize --pure`
pro cílové Q8_0 nebo Q4_0. Q4_0 tedy nevzniká opětovnou kvantizací Q8_0.
Po úspěchu se dočasný FP32 soubor smaže.

Python binding a nástroj pro převod používají stejný zdrojový llama.cpp,
který je připnutý submodulem v `llama-cpp-python`. První instalace stáhne aktuální
verzi bindingu, opakovaný běh ji automaticky neaktualizuje.
Revize Google checkpointu, commit llama.cpp a SHA256 výsledku jsou v manifestech
vedle modelů. Manifesty umožňují přeskočit již správně připravené modely.
Instalační skript ale při opakování může znovu kontrolovat Python závislosti
a sestavovat binding; nejedná se o úplný lock všech verzí Python balíčků.

Kontrola GGUF ověřuje architekturu, kvantizační typ, metadata obou Dense projekcí,
výstupní rozměr a přítomnost kvantizovaných tenzorů. Jde o kontrolu struktury
souboru, nikoliv test kvality nebo běhu inference.

## Volby instalace

Pouze Q8_0:

```bash
bash main/quantized_models/setup_embeddinggemma.sh --quantization Q8_0
```

Výchozí sestavení používá CPU. Pro NVIDIA GPU můžeš použít:

```bash
bash main/quantized_models/setup_embeddinggemma.sh --cuda
```

To vyžaduje nainstalovaný CUDA Toolkit s dostupným `nvcc`; samotné CUDA
v PyTorchi nebo NVIDIA ovladač nestačí pro sestavení tohoto samostatného backendu.
Skript CUDA Toolkit neinstaluje. Kvantizace vah probíhá na CPU i při `--cuda`;
CUDA se používá pro následnou inferenci v `llama-cpp-python`.
Počet paralelních kompilačních vláken lze nastavit například
`BUILD_JOBS=2 bash main/quantized_models/setup_embeddinggemma.sh`.

## Generování embeddingů po dokončení přípravy

Q8_0, z kořene projektu:

```bash
.venv/bin/python main/quantized_models/create_embeddings_random.py \
  --quantization Q8_0 \
  --model-path main/quantized_models/models/embeddinggemma-300m-qat-Q8_0.gguf
```

Q4_0:

```bash
.venv/bin/python main/quantized_models/create_embeddings_random.py \
  --quantization Q4_0 \
  --model-path main/quantized_models/models/embeddinggemma-300m-qat-Q4_0.gguf
```

Při instalaci s `--cuda` přidej ke generování `--n-gpu-layers -1`.
Instalační skript na konci vypíše odpovídající příkazy s absolutními cestami.

Výstupy jsou v `outputs/random/embeddinggemma_q8_0/` a
`outputs/random/embeddinggemma_q4_0/`. Používají původní random splity,
klasifikační prompt, 768 rozměrů a L2 normalizaci. Změna backendu může vedle
kvantizace přinést také rozdíly v tokenizaci a numerických výpočtech;
pro izolované měření vlivu kvantizace je vhodná i plovoucí GGUF reference
ze stejného checkpointu se stejným zpracováním vstupů.

Zdrojové nástroje a stažené checkpointy jsou v ignorované `.model_cache/`,
připravené GGUF v ignorované `models/`. Existující datasety a původní embeddingy
se nemění. Instalační skript přidává a podle potřeby mění balíčky ve společném `.venv`.

Při přípravě těchto skriptů byla ověřena pouze syntaxe Bash a Pythonu.
Instalace, stahování, sestavení, převod ani inference nebyly spuštěny.

Podklady: [llama-cpp-python instalace](https://github.com/abetlen/llama-cpp-python),
[GGUF převodník](https://github.com/ggml-org/llama.cpp/blob/master/convert_hf_to_gguf.py),
[kvantizační nástroj](https://github.com/ggml-org/llama.cpp/blob/master/tools/quantize/quantize.cpp).

## Klasifikace: k-NN, logistická regrese a MLP

Ze složky `main/quantized_models`:

```bash
../../.venv/bin/python run_all.py
```

Výchozí varianta je **Q8_0**. Spouštěč používá již vytvořené embeddingy;
generování embeddingů, přípravu modelů ani instalaci nespouští.
Pokud chybí train nebo validation NPZ pro zvolenou variantu, skončí před trénováním.

Po vygenerování embeddingů Q4_0 lze spustit:

```bash
../../.venv/bin/python run_all.py --quantization Q4_0
```

Nebo obě varianty postupně:

```bash
../../.venv/bin/python run_all.py --quantization both
```

Z kořene projektu odpovídá prvnímu příkazu
`.venv/bin/python main/quantized_models/run_all.py`.

Pořadí a nastavení jsou stejné jako v `main/intent_classification/random/embeddinggemma`:

| Skript | Hledané parametry |
|---|---|
| `train_knn.py` | k od 1 do 20 |
| `train_logistic_regression.py` | 20 hodnot C geometricky od 0.001 do 1000 |
| `train_mlp.py` | 100 dvojic skrytých vrstev; každá má velikost 2 až 1024 v mocninách dvojky |

Učení používá jen train, výběr parametrů a report používají validation macro F1.
Stejně jako původní skripty tato klasifikace zatím nevyhodnocuje test.
Hyperparametry, metriky, random seed MLP, řešení shod a grafy zůstávají původní.
MLP běží přes scikit-learn na CPU.

Každý skript můžeš spustit i samostatně, například
`../../.venv/bin/python train_knn.py --quantization Q8_0`.
Klasifikace vyžaduje také scikit-learn a matplotlib; instalační skript je nyní
zahrnuje. Pokud chybí ve starším prostředí, ze složky `main/quantized_models`
je doplň bez opakování celé přípravy:

```bash
uv pip install --python ../../.venv/bin/python 'scikit-learn>=1.5,<2' matplotlib
```

Výsledky se ukládají do `results/random/embeddinggemma_q8_0/` nebo
`results/random/embeddinggemma_q4_0/`, vždy zvlášť pro každý klasifikátor.
Obsahují `hyperparameters.csv`, `hyperparameters.png`, `best_result.txt`
a při spuštění přes `run_all.py` také `run.log`.
Opakované spuštění přepíše výsledky příslušných klasifikátorů v této nové složce.
Při chybě jednoho skriptu se další nespouštějí.

U nových klasifikačních skriptů byla zkontrolována syntaxe a shoda trénovací
části s původními soubory. Trénování ani spouštěč při přípravě spuštěny nebyly.
