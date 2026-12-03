"""Fine-tuning EmbeddingGemmy pro přímou klasifikaci intentů včetně OOS."""

import json
import sys
from pathlib import Path

import torch
from torch import nn


EXPERIMENT_DIR = Path(__file__).resolve().parent
DATASET_DIR = EXPERIMENT_DIR / "datasets"
OUTPUT_DIR = EXPERIMENT_DIR / "outputs" / "embeddinggemma_direct_classification"
CLASSIFICATION_PROMPT = "task: classification | query: "


class IntentClassifier(nn.Module):
    def __init__(self, encoder, num_classes):
        super().__init__()
        self.encoder = encoder

        # Klasifikační vrstva dostává celý embedding (768 hodnot) a vrací
        # jedno skóre pro každou třídu. U nás 56 intentů + oos = 57 skóre.
        embedding_dim = encoder.get_embedding_dimension()
        self.classifier = nn.Linear(embedding_dim, num_classes)
        self.loss_function = nn.CrossEntropyLoss()

    def forward(self, features, labels=None):
        # Přímé volání encoderu zachová gradient pro LoRA adaptéry.
        # features obsahuje připravené tokeny celé dávky zpráv.
        embeddings = self.encoder(features)["sentence_embedding"]

        # Tady se připojuje klasifikační vrstva. Pro 4 zprávy převede
        # tensor tvaru [4, 768] na [4, 57]. Dtype sjednotí formát čísel.
        logits = self.classifier(embeddings.to(dtype=self.classifier.weight.dtype))
        result = {"logits": logits}

        if labels is not None:
            # labels obsahuje jeden index správné třídy na zprávu.
            # CrossEntropyLoss očekává přímo logity a sama počítá log-softmax.
            result["loss"] = self.loss_function(logits.float(), labels)

        return result


def collate_batch(records, encoder):
    """Připraví tokeny vstupních zpráv a jejich číselné štítky pro Trainer."""
    texts = [record["text"] for record in records]
    features = encoder.preprocess(texts, prompt=CLASSIFICATION_PROMPT)
    labels = torch.tensor([record["label"] for record in records], dtype=torch.long)
    return {"features": features, "labels": labels}


def main():
    # Unsloth se musí importovat před Transformers, aby mohl připravit optimalizace.
    from unsloth import FastSentenceTransformer
    from datasets import load_dataset
    from sklearn.metrics import accuracy_score, f1_score
    from transformers import EarlyStoppingCallback, Trainer, TrainingArguments, set_seed

    # Použijeme stejný nástroj pro graf loss jako u experimentu s trojicemi.
    sys.path.insert(0, str(EXPERIMENT_DIR.parent))
    from triplet_loss_3_sentences.plot_training import plot_training

    # Trainer dostane hotové dvojice text + label ze současného random splitu.
    with (DATASET_DIR / "label_to_id.json").open(encoding="utf-8") as file:
        label_to_id = json.load(file)
    num_classes = len(label_to_id)
    if "oos" not in label_to_id or set(label_to_id.values()) != set(range(num_classes)):
        raise ValueError("Mapa musí obsahovat oos a souvislé indexy tříd od nuly.")

    datasets = load_dataset(
        "json",
        data_files={
            "train": str(DATASET_DIR / "train.jsonl"),
            "validation": str(DATASET_DIR / "validation.jsonl"),
        },
    )
    print(f"Train: {len(datasets['train'])}, validace: {len(datasets['validation'])}, tříd: {num_classes}")

    # Stejný výchozí checkpoint, délka vstupu a LoRA jako u TripletLoss.
    set_seed(42)
    encoder = FastSentenceTransformer.from_pretrained(
        model_name="google/embeddinggemma-300m",
        max_seq_length=256,
        dtype=torch.bfloat16,
        load_in_4bit=False,
        load_in_16bit=True,
        full_finetuning=False,
    )
    encoder = FastSentenceTransformer.get_peft_model(
        encoder,
        r=8,
        target_modules=["q_proj", "v_proj"],
        lora_alpha=8,
        lora_dropout=0.0,
        bias="none",
        task_type="FEATURE_EXTRACTION",
    )

    # Tady oba díly spojíme ještě před vytvořením Traineru. Optimizér tím
    # dostane trénovatelné parametry LoRA i nové lineární vrstvy.
    model = IntentClassifier(encoder, num_classes)
    for name, part in (("Encoder s LoRA", encoder), ("Klasifikační vrstva", model.classifier)):
        trainable = sum(parameter.numel() for parameter in part.parameters() if parameter.requires_grad)
        print(f"{name} — trénovatelné parametry: {trainable:,}")

    def data_collator(records):
        return collate_batch(records, encoder)

    def compute_metrics(eval_prediction):
        logits, labels = eval_prediction
        predictions = logits.argmax(axis=1)
        return {
            "accuracy": accuracy_score(labels, predictions),
            "macro_f1": f1_score(labels, predictions, labels=list(range(num_classes)), average="macro", zero_division=0),
        }

    args = TrainingArguments(
        output_dir=str(OUTPUT_DIR),
        per_device_train_batch_size=4,
        per_device_eval_batch_size=4,
        gradient_accumulation_steps=4,
        learning_rate=2e-5,
        num_train_epochs=30,
        bf16=True,
        # Collator potřebuje původní sloupec text k tokenizaci.
        remove_unused_columns=False,
        eval_strategy="epoch",
        eval_on_start=True,
        logging_strategy="epoch",
        save_strategy="epoch",
        save_total_limit=2,
        # Checkpoint ukládá společný PyTorch model včetně klasifikační vrstvy.
        save_safetensors=False,
        load_best_model_at_end=True,
        metric_for_best_model="eval_loss",
        greater_is_better=False,
        report_to="none",
    )
    trainer = Trainer(
        model=model,
        args=args,
        train_dataset=datasets["train"],
        eval_dataset=datasets["validation"],
        data_collator=data_collator,
        compute_metrics=compute_metrics,
        callbacks=[EarlyStoppingCallback(early_stopping_patience=3, early_stopping_threshold=0.0001)],
    )

    # Trainer opakuje forward, backward a aktualizaci vah. Na konci
    # obnoví celý nejlepší checkpoint podle validační cross-entropy.
    trainer.train()
    trainer.save_state()

    if trainer.is_world_process_zero():
        print("Nejlepší checkpoint:", trainer.state.best_model_checkpoint)
        print("Nejlepší validační cross-entropy:", trainer.state.best_metric)

        # Export modelu pro predikci má tři části. Sloučený encoder vytváří
        # embedding, váhy hlavy z něj počítají skóre a mapa dává skóre názvy.
        encoder.prompts["classification"] = CLASSIFICATION_PROMPT
        encoder.default_prompt_name = "classification"
        encoder.save_pretrained_merged(str(OUTPUT_DIR / "merged_model"), save_method="merged_16bit")
        torch.save(model.classifier.cpu().state_dict(), OUTPUT_DIR / "classifier.pt")
        with (OUTPUT_DIR / "label_to_id.json").open("w", encoding="utf-8") as file:
            json.dump(label_to_id, file, ensure_ascii=False, indent=2)
            file.write("\n")

        plot_training(trainer.state.log_history, OUTPUT_DIR, loss_label="Cross-entropy")
        print("Výsledky jsou v:", OUTPUT_DIR)


if __name__ == "__main__":
    main()
