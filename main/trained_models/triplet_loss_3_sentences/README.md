# Fine-tuning s TripletLoss na trojicích vět

Každý příklad pro fine-tuning obsahuje tři věty. `anchor` je výchozí věta,
`positive` má stejný intent a `negative` má jiný intent. Tato složka
obsahuje přípravu trojic, fine-tuning a následnou klasifikaci.

`prepare_training_data.py` a `train_embeddinggemma.py` jsou tvoje dosavadní skripty.
Nové skripty níže používají již uložený fine-tunovaný model. EmbeddingGemmu znovu netrénují.

## Spuštění celé pipeline

Ze složky `main/trained_models/triplet_loss_3_sentences` ve společném prostředí:

```bash
uv run run_all.py
```

Nebo z kořene projektu s výslovnou volbou společného prostředí:

```bash
uv run --no-project --python /home/martin/Bakalarka-/.venv/bin/python main/trained_models/triplet_loss_3_sentences/run_all.py
```

`run_all.py` spustí postupně:

1. `create_embeddings.py` — načte původní random splity a vytvoří embeddingy.
2. `train_knn.py` — vyzkouší k od 1 do 20.
3. `train_logistic_regression.py` — vyzkouší 20 hodnot C od 0.001 do 1000.
4. `train_mlp.py` — vyzkouší 100 dvojic velikostí skrytých vrstev jako dříve.

Stejně jako dříve lze každý skript spustit samostatně pomocí `uv run název.py`.
MLP trénuje na CPU a prohledávání 100 konfigurací může trvat déle.

## Podobnost s předchozím kódem

Klasifikační skripty jsou přímé kopie skriptů z
`main/intent_classification/random/embeddinggemma`. Změnily se pouze cesty
k embeddingům a výsledkům a související komentář. Smyčky, hyperparametry,
metriky, výběr podle validačního macro F1 a grafy zůstaly stejné.
Každý skript obsahuje celý svůj postup přímo, bez sdílených pomocných modulů.

Vektorizace vychází z bloku EmbeddingGemmy ve
`main/embedding_models/create_embeddings_random.py`. Načítá lokální model místo
modelu z Hugging Face; blok ModernBERT je vynechaný. Zachovává prompt
`task: classification | query: `, L2 normalizaci, pořadí vět a formát NPZ.
Prompt předaný do `encode()` přepíše uložený výchozí prompt, nepřidává se dvakrát.
Kontrola existujících vektorů navíc ověřuje, že nejsou starší než export modelu.

## Cesty

Vstupní data:

```text
main/split_datasets/random/train.jsonl
main/split_datasets/random/validation.jsonl
main/split_datasets/random/test.jsonl
```

Model a výstupy pod `main/trained_models/triplet_loss_3_sentences/outputs/embeddinggemma_random_5ep/`:

| Složka | Obsah |
|---|---|
| `merged_model/` | existující fine-tunovaný model, který se pouze načítá |
| `embeddings/` | nové `train.npz`, `validation.npz`, `test.npz` |
| `classification/train_knn/` | výsledky k-NN |
| `classification/train_logistic_regression/` | výsledky logistické regrese |
| `classification/train_mlp/` | výsledky MLP |

Každý klasifikátor stejně jako dříve vytvoří `hyperparameters.csv`,
`hyperparameters.png` a `best_result.txt`. Při spuštění přes `run_all.py`
vznikne také průběžný `run.log`. V `classification/create_embeddings/`
je log vektorizace.

Klasifikátory se učí pouze na train a vybírají parametry podle validation.
Test se pouze vektorizuje; klasifikační skripty jej nečtou ani nevyhodnocují.
Žádný skript této pipeline nespouští fine-tuning nebo nepřepíná Git branch.

Původní experimenty, model a datasety se nepřepisují. Opakované spuštění
klasifikátorů přepíše jejich nové výsledky v této složce.

Validační sada již sloužila i k výběru epochy embeddingového modelu;
validační metriky tedy nejsou nezávislé testovací hodnocení. Fine-tunovaný
model má limit 256 tokenů, původní vektorizace limit explicitně nenastavovala.

Při přípravě byla ověřena pouze syntaxe a změny proti původním skriptům.
Vektorizace ani trénování klasifikátorů nebyly spuštěny.

## Graf fine-tuningu a automatické zastavení

`train_embeddinggemma.py` nyní po trénování ukládá do stejné složky jako
`trainer_state.json` soubory `learning_curve.png`, `learning_curve.svg`
a `learning_curve.csv`. Zobrazuje skutečnou logovanou trénovací loss a validační
loss podle epoch. Epocha 0 je validace původního modelu před učením.
Souhrnná `train_loss` za celý běh se nevydává za loss poslední epochy.
Nové běhy logují trénovací loss jednou za epochu. Starší běh má záznamy po
10 aktualizacích, které graf zachová na odpovídajících zlomkových epochách.

Graf lze vytvořit i bez nového trénování z již uložené historie:

```bash
uv run plot_training.py
```

Jiný běh lze zvolit argumentem `uv run plot_training.py cesta/ke/složce`.

Early stopping v `train_embeddinggemma.py` sleduje validační loss. Po třech
po sobě jdoucích kontrolách bez poklesu o více než `0.0001` vůči dosavadnímu
nejlepšímu výsledku ukončí učení. Na konci se načte nejlepší uložený checkpoint.
`early_stopping_threshold` je minimální zlepšení, nikoliv požadovaná cílová loss.
Skript má horní limit `num_train_epochs=30`. Uložený běh ve složce
`embeddinggemma_random_5ep` skončil po 24 epochách a nejlepší checkpoint
je z 23. epochy.

Cestu pro nový trénovací běh určuje `output_dir` v `train_embeddinggemma.py`.
Při změně výstupní složky uprav odpovídající cesty také ve vektorizaci,
klasifikátorech, spouštěči a skriptu pro graf.
