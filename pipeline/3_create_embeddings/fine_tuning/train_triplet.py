"""Fine-tune EmbeddingGemma on triplets from the current random split."""

from pathlib import Path


STAGE = Path(__file__).resolve().parents[1]
TRIPLET_DIR = STAGE / "outputs" / "training_data" / "triplet"
OUTPUT_DIR = STAGE / "outputs" / "models" / "embeddinggemma_triplet"
PROMPT = "task: classification | query: "


def main():
    # Unsloth applies its patches before the other training libraries are loaded.
    from unsloth import FastSentenceTransformer
    import torch
    from datasets import load_dataset
    from sentence_transformers import SentenceTransformerTrainer, SentenceTransformerTrainingArguments, losses
    from transformers import EarlyStoppingCallback

    from plot_training import plot_training

    dataset = load_dataset("json", data_files={
        "train": str(TRIPLET_DIR / "train_triplets.jsonl"),
        "validation": str(TRIPLET_DIR / "val_triplets.jsonl"),
    })
    model = FastSentenceTransformer.from_pretrained(
        model_name="google/embeddinggemma-300m",
        max_seq_length=256,
        dtype=torch.bfloat16,
        load_in_4bit=False,
        load_in_16bit=True,
        full_finetuning=False,
    )
    model = FastSentenceTransformer.get_peft_model(
        model, r=8, target_modules=["q_proj", "v_proj"], lora_alpha=8,
        lora_dropout=0.0, bias="none", task_type="FEATURE_EXTRACTION",
    )

    # Use the same prompt for all three texts and the same settings as the original run.
    loss = losses.TripletLoss(model=model, distance_metric=losses.TripletDistanceMetric.COSINE, triplet_margin=0.2)
    args = SentenceTransformerTrainingArguments(
        output_dir=str(OUTPUT_DIR),
        per_device_train_batch_size=4,
        per_device_eval_batch_size=4,
        gradient_accumulation_steps=4,
        learning_rate=2e-5,
        num_train_epochs=30,
        bf16=True,
        prompts={name: PROMPT for name in ("anchor", "positive", "negative")},
        eval_strategy="epoch",
        eval_on_start=True,
        save_strategy="epoch",
        save_total_limit=2,
        load_best_model_at_end=True,
        metric_for_best_model="eval_loss",
        greater_is_better=False,
        logging_strategy="epoch",
        report_to="none",
    )
    trainer = SentenceTransformerTrainer(
        model=model,
        args=args,
        train_dataset=dataset["train"],
        eval_dataset=dataset["validation"],
        loss=loss,
        callbacks=[EarlyStoppingCallback(early_stopping_patience=3, early_stopping_threshold=0.0001)],
    )
    trainer.train()
    model.prompts["classification"] = PROMPT
    model.default_prompt_name = "classification"
    trainer.save_state()
    plot_training(trainer.state.log_history, OUTPUT_DIR)
    model.save_pretrained_merged(str(OUTPUT_DIR / "merged_model"), save_method="merged_16bit")


if __name__ == "__main__":
    main()
