import sys
from pathlib import Path

from unsloth import FastSentenceTransformer
from datasets import load_dataset
from sentence_transformers import losses
from sentence_transformers import SentenceTransformerTrainingArguments
from sentence_transformers import SentenceTransformerTrainer
from sentence_transformers import SentenceTransformer
from transformers import EarlyStoppingCallback

import torch

# Sdílený graf průběhu používá stejný formát jako původní experiment.
experiment_dir = Path(__file__).resolve().parent
sys.path.insert(0, str(experiment_dir.parent))
from triplet_loss_3_sentences.plot_training import plot_training

# Ověření dostupnosti GPU pro PyTorch
gpu_dostupna = torch.cuda.is_available()
print("GPU dostupná:", gpu_dostupna)

if gpu_dostupna:
    bf16_podporovano = torch.cuda.is_bf16_supported(
        including_emulation=False
    )
    print("GPU podporuje BF16:", bf16_podporovano)

# Načtení předtrénovaného embeddingového modelu
model = FastSentenceTransformer.from_pretrained(
    model_name="google/embeddinggemma-300m",
    max_seq_length=256,
    dtype=torch.bfloat16,   
    load_in_4bit=False,
    load_in_16bit=True,
    full_finetuning=False,
)
print("Model byl načten.")

pocet_parametru = 0
pocet_trenovatelnych_parametru = 0

for parametr in model.parameters():
    pocet_parametru += parametr.numel()
    if parametr.requires_grad:
        pocet_trenovatelnych_parametru += parametr.numel()

print("Celkový počet parametrů pred LoRA:", pocet_parametru)
print("Celkovy poce trenovatelnych paramteru pred LoRA", pocet_trenovatelnych_parametru)

# Přidání trénovatelných LoRA adaptérů
model = FastSentenceTransformer.get_peft_model(
    model,
    r=8,
    target_modules=["q_proj", "v_proj"],
    lora_alpha=8,
    lora_dropout=0.0,
    bias="none",
    task_type="FEATURE_EXTRACTION",
)

pocet_parametru = 0
pocet_trenovatelnych_parametru = 0

for parametr in model.parameters():
    pocet_parametru += parametr.numel()
    if parametr.requires_grad:
        pocet_trenovatelnych_parametru += parametr.numel()

print("Celkový počet parametrů po LoRA:", pocet_parametru)
print("Celkovy poce trenovatelnych paramteru po LoRA", pocet_trenovatelnych_parametru)

# Kontrola trénovatelných parametrů mimo LoRA adaptéry
for nazev, parametr in model.named_parameters():
    if parametr.requires_grad and "lora_" not in nazev:
        print(nazev, parametr.shape, parametr.numel())


triplets_dir = experiment_dir / "datasets_triplets"
output_dir = experiment_dir / "outputs" / "embeddinggemma_random_all_to_all"

# Načtení připravených trénovacích trojic
train_dataset = load_dataset(
    "json",
    data_files=str(triplets_dir / "train_triplets.jsonl"),
    split="train",
)

val_dataset = load_dataset(
    "json",
    data_files={"validation": str(triplets_dir / "val_triplets.jsonl")},
    split="validation",
)

# Loss porovnávající vzdálenosti v každé trojici
loss_funkce = losses.TripletLoss(
    model=model,
    distance_metric=losses.TripletDistanceMetric.COSINE,
    triplet_margin=0.2,
)

klasifikacni_prompt = "task: classification | query: "

trenovaci_prompty = {
    "anchor": klasifikacni_prompt,
    "positive": klasifikacni_prompt,
    "negative": klasifikacni_prompt,
}

# Základ nastavení trénování, který budeme postupně doplňovat
trenovaci_argumenty = SentenceTransformerTrainingArguments(
    output_dir=str(output_dir),

    per_device_train_batch_size=8,
    gradient_accumulation_steps=2,
    learning_rate=2e-5,
    num_train_epochs=30,  # Horní limit; early stopping může běh ukončit dříve.
    bf16=True,
    prompts=trenovaci_prompty,

    eval_strategy="epoch",
    eval_on_start=True,
    per_device_eval_batch_size=4,

    save_strategy="epoch",
    save_total_limit=2,
    load_best_model_at_end=True,
    metric_for_best_model="eval_loss",
    greater_is_better=False,

    # Trénovací loss zaznamenáme za každou epochu stejně jako validační loss.
    logging_strategy="epoch",
    report_to="none",
)

efektivni_davka = (
    trenovaci_argumenty.per_device_train_batch_size
    * trenovaci_argumenty.gradient_accumulation_steps
)
print("Trojic na jednu aktualizaci:", efektivni_davka)
print("Learning rate:", trenovaci_argumenty.learning_rate)
print("Počet epoch:", trenovaci_argumenty.num_train_epochs)

# Propojení modelu, dat, loss funkce a nastavení
trainer = SentenceTransformerTrainer(
    model=model,
    args=trenovaci_argumenty,
    train_dataset=train_dataset,
    eval_dataset=val_dataset,
    loss=loss_funkce,
    # Kontrola proběhne při validaci po každé epoše.
    # Nejde o cílovou loss: threshold určuje minimální velikost zlepšení.
    callbacks=[
        EarlyStoppingCallback(
            early_stopping_patience=3,
            early_stopping_threshold=0.0001,
        ),
    ],
)

vysledek_trenovani = trainer.train()

# Uložení promptu do konfigurace modelu
model.prompts["classification"] = klasifikacni_prompt
model.default_prompt_name = "classification"

# Uložení historie metrik a informace o nejlepším checkpointu
trainer.save_state()

# Graf zahrnuje průběh celého běhu, i když se na konci načetla nejlepší epocha.
plot_training(trainer.state.log_history, trenovaci_argumenty.output_dir)

print("Nejlepší checkpoint:", trainer.state.best_model_checkpoint)
print("Nejlepší validační loss:", trainer.state.best_metric)

# Uložení celého modelu se začleněnými LoRA změnami
model.save_pretrained_merged(
    str(output_dir / "merged_model"),
    save_method="merged_16bit",
)

print("Sloučený model byl uložen.")
