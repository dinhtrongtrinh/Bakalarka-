"""Fine-tune EmbeddingGemma for direct intent classification, including OOS."""

import json
from pathlib import Path

import torch
from torch import nn


EXPERIMENT_DIR = Path(__file__).resolve().parent
DATASET_DIR = EXPERIMENT_DIR.parent / "outputs" / "training_data" / "cross_entropy"
OUTPUT_DIR = EXPERIMENT_DIR.parent / "outputs" / "models" / "embeddinggemma_cross_entropy"
CLASSIFICATION_PROMPT = "task: classification | query: "


class IntentClassifier(nn.Module):
    def __init__(self, encoder, num_classes):
        super().__init__()
        self.encoder = encoder

        # Map each embedding to one logit per class, including OOS.
        embedding_dim = encoder.get_embedding_dimension()
        self.classifier = nn.Linear(embedding_dim, num_classes)
        self.loss_function = nn.CrossEntropyLoss()

    def forward(self, features, labels=None):
        # Call the encoder directly so gradients reach the LoRA adapters.
        embeddings = self.encoder(features)["sentence_embedding"]

        # Match the embedding dtype to the classification head.
        logits = self.classifier(embeddings.to(dtype=self.classifier.weight.dtype))
        result = {"logits": logits}

        if labels is not None:
            # CrossEntropyLoss expects logits and one integer label per message.
            result["loss"] = self.loss_function(logits.float(), labels)

        return result


def collate_batch(records, encoder):
    """Tokenize messages and collect their integer labels."""
    texts = [record["text"] for record in records]
    features = encoder.preprocess(texts, prompt=CLASSIFICATION_PROMPT)
    labels = torch.tensor([record["label"] for record in records], dtype=torch.long)
    return {"features": features, "labels": labels}


def main():
    # Import Unsloth before Transformers so it can apply its patches.
    from unsloth import FastSentenceTransformer
    from datasets import load_dataset
    from sklearn.metrics import accuracy_score, f1_score
    from transformers import EarlyStoppingCallback, Trainer, TrainingArguments, set_seed

    # Share the loss plotting code with the triplet experiment.
    from plot_training import plot_training

    # Use prepared text and label pairs from the current random split.
    with (DATASET_DIR / "label_to_id.json").open(encoding="utf-8") as file:
        label_to_id = json.load(file)
    num_classes = len(label_to_id)
    if "oos" not in label_to_id or set(label_to_id.values()) != set(range(num_classes)):
        raise ValueError("The label map must include OOS and use consecutive indices starting at zero.")

    datasets = load_dataset(
        "json",
        data_files={
            "train": str(DATASET_DIR / "train.jsonl"),
            "validation": str(DATASET_DIR / "validation.jsonl"),
        },
    )
    print(f"Train: {len(datasets['train'])}, validation: {len(datasets['validation'])}, classes: {num_classes}")

    # Use the same starting checkpoint and LoRA settings as Triplet Loss.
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

    # Train the encoder adapters and the classification head together.
    model = IntentClassifier(encoder, num_classes)
    for name, part in (("Encoder with LoRA", encoder), ("Classification head", model.classifier)):
        trainable = sum(parameter.numel() for parameter in part.parameters() if parameter.requires_grad)
        print(f"{name} — trainable parameters: {trainable:,}")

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
        # Keep the text column for tokenization in the collator.
        remove_unused_columns=False,
        eval_strategy="epoch",
        eval_on_start=True,
        logging_strategy="epoch",
        save_strategy="epoch",
        save_total_limit=2,
        # Save the full PyTorch model including the classification head.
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
    # Restore the checkpoint with the best validation cross-entropy.
    trainer.train()
    trainer.save_state()

    if trainer.is_world_process_zero():
        print("Best checkpoint:", trainer.state.best_model_checkpoint)
        print("Best validation cross-entropy:", trainer.state.best_metric)

        # Export the merged encoder, head weights, and label map.
        encoder.prompts["classification"] = CLASSIFICATION_PROMPT
        encoder.default_prompt_name = "classification"
        encoder.save_pretrained_merged(str(OUTPUT_DIR / "merged_model"), save_method="merged_16bit")
        torch.save(model.classifier.cpu().state_dict(), OUTPUT_DIR / "classifier.pt")
        with (OUTPUT_DIR / "label_to_id.json").open("w", encoding="utf-8") as file:
            json.dump(label_to_id, file, ensure_ascii=False, indent=2)
            file.write("\n")

        plot_training(trainer.state.log_history, OUTPUT_DIR, loss_label="Cross-entropy")
        print("Results saved to:", OUTPUT_DIR)


if __name__ == "__main__":
    main()
