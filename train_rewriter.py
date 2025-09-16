import os
import subprocess
from typing import Tuple

import pandas as pd
from datasets import Dataset, load_dataset
from transformers import (
    T5ForConditionalGeneration,
    T5TokenizerFast,
    Trainer,
    TrainingArguments,
)
import torch


def _have_kaggle_credentials() -> bool:
    if os.environ.get("KAGGLE_USERNAME") and os.environ.get("KAGGLE_KEY"):
        return True
    kaggle_json = os.path.expanduser("~/.kaggle/kaggle.json")
    return os.path.exists(kaggle_json)


def _download_jigsaw(dest_dir: str) -> Tuple[str, str]:
    os.makedirs(dest_dir, exist_ok=True)
    # Jigsaw Unintended Bias in Toxicity Classification
    cmd = [
        "kaggle", "competitions", "download",
        "-c", "jigsaw-unintended-bias-in-toxicity-classification",
        "-p", dest_dir,
        "-f", "train.csv"
    ]
    subprocess.run(cmd, check=True)
    zip_path = os.path.join(dest_dir, "train.csv.zip")
    if os.path.exists(zip_path):
        import zipfile
        with zipfile.ZipFile(zip_path, 'r') as zf:
            zf.extractall(dest_dir)
    train_csv = os.path.join(dest_dir, "train.csv")
    return train_csv, dest_dir


def _load_hf_civil_comments(max_rows: int = 120000) -> Dataset:
    ds = load_dataset("civil_comments", split="train")
    # Ensure columns exist
    df = ds.to_pandas()[["text", "toxicity"]].dropna()
    df = df.sample(frac=1.0, random_state=42).head(max_rows)
    inputs, targets = [], []
    for text, score in zip(df["text"].tolist(), df["toxicity"].tolist()):
        text = str(text).strip()
        if not text:
            continue
        if float(score) >= 0.5:
            targets.append("Please rephrase respectfully.")
        else:
            targets.append(text)
        inputs.append(f"detoxify: {text}")
    return Dataset.from_dict({"input_text": inputs, "target_text": targets})


def _prepare_pair_dataset_from_csv(train_csv: str, max_rows: int = 120000) -> Dataset:
    df = pd.read_csv(train_csv)
    df = df[["comment_text", "target"]].dropna()
    df = df.sample(frac=1.0, random_state=42).head(max_rows)

    inputs = []
    targets = []
    for text, score in zip(df["comment_text"].tolist(), df["target"].tolist()):
        text = str(text).strip()
        if not text:
            continue
        if float(score) >= 0.5:
            targets.append("Please rephrase respectfully.")
        else:
            targets.append(text)
        inputs.append(f"detoxify: {text}")

    dataset = Dataset.from_dict({"input_text": inputs, "target_text": targets})
    return dataset


def train_t5_rewriter(output_dir: str = "rewriter_model", base_model: str = "t5-small", max_steps: int = 2000):
    data_dir = os.path.join(os.path.dirname(__file__), "data")
    if _have_kaggle_credentials():
        try:
            train_csv, _ = _download_jigsaw(data_dir)
            dataset = _prepare_pair_dataset_from_csv(train_csv)
        except Exception:
            dataset = _load_hf_civil_comments()
    else:
        dataset = _load_hf_civil_comments()

    tokenizer = T5TokenizerFast.from_pretrained(base_model)
    model = T5ForConditionalGeneration.from_pretrained(base_model)

    def preprocess(batch):
        model_inputs = tokenizer(batch["input_text"], truncation=True, padding="max_length", max_length=128)
        labels = tokenizer(batch["target_text"], truncation=True, padding="max_length", max_length=64)
        model_inputs["labels"] = labels["input_ids"]
        return model_inputs

    tokenized = dataset.map(preprocess, batched=True, remove_columns=["input_text", "target_text"])

    args = TrainingArguments(
        output_dir=output_dir,
        learning_rate=3e-4,
        per_device_train_batch_size=8,
        num_train_epochs=1,
        max_steps=max_steps,
        logging_steps=50,
        save_steps=500,
        save_total_limit=2,
        fp16=torch.cuda.is_available(),
        report_to=[],
    )

    trainer = Trainer(
        model=model,
        args=args,
        train_dataset=tokenized,
        tokenizer=tokenizer,
    )

    trainer.train()
    os.makedirs(output_dir, exist_ok=True)
    tokenizer.save_pretrained(output_dir)
    model.save_pretrained(output_dir)
    print(f"Rewriter model saved to {output_dir}")


if __name__ == "__main__":
    out = os.path.join(os.path.dirname(__file__), "rewriter_model")
    train_t5_rewriter(output_dir=out)


