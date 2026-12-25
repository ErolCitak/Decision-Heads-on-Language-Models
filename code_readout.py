"""
Code Readout — LoRA Fine-tuned Decision Head

Reads the same W_lm option-token logits as lm_verbalizer,
but fine-tunes the backbone with LoRA so hidden states learn to
project better signal into those fixed W_lm rows.

Model   : Qwen/Qwen3.5-0.8B
Dataset : Twitter Airline Sentiment (10 classes, 9178 rows)
Result  : Zero-shot 34.7% → 1 epoch LoRA → 65.0% accuracy
"""

import math
import random
from pathlib import Path

import torch
from torch.utils.data import Dataset as TorchDataset, DataLoader
from tqdm import tqdm
from datasets import load_dataset
from transformers import AutoTokenizer, AutoModelForCausalLM, DataCollatorWithPadding
from peft import LoraConfig, get_peft_model, PeftModel
from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score, f1_score, confusion_matrix, classification_report
import matplotlib.pyplot as plt


# ── Config ─────────────────────────────────────────────────────────────────
MODEL_ID = "Qwen/Qwen3.5-0.8B"
DEVICE = "mps"
BATCH_SIZE = 4
NUM_EPOCHS = 1
LR = 1e-4
RANDOM_STATE = 42
SAVE_DIR = Path("tuned_models/code_readout_qwen35_epoch1")


# ── Numerically Stable Softmax ─────────────────────────────────────────────
def softmax(logits: list[float], epsilon: float = 1e-12) -> list[float]:
    max_logit = max(logits)
    exp_logits = [math.exp(logit - max_logit) for logit in logits]
    denominator = sum(exp_logits) + epsilon
    return [value / denominator for value in exp_logits]


# ── Dataset ────────────────────────────────────────────────────────────────
def load_airline_dataset():
    ds = load_dataset("osanseviero/twitter-airline-sentiment")
    df = ds["train"].to_pandas()
    df = df[df["negativereason"].notna()][["text", "negativereason"]].reset_index(drop=True)

    all_labels = sorted(df["negativereason"].unique().tolist())
    df["label_idx"] = df["negativereason"].apply(lambda x: all_labels.index(x))

    train_df, test_df = train_test_split(
        df, test_size=0.25, stratify=df["label_idx"], random_state=RANDOM_STATE
    )
    return train_df.reset_index(drop=True), test_df.reset_index(drop=True), all_labels


# ── Prompt Formatting ──────────────────────────────────────────────────────
SYSTEM_MESSAGE = "Read the text and options. Then only return the code of the best option."


def tweet_to_decision(tweet_text: str, all_labels: list[str], tokenizer) -> dict:
    options_str = "\n".join(
        f"{chr(65 + i)}: {label}" for i, label in enumerate(all_labels)
    )
    user_message = (
        f"Tweet text:\n{tweet_text}\n\n"
        f"Question:\nWhat is the reason of this negative tweet text?\n\n"
        f"Options:\n{options_str}"
    )

    messages = [
        {"role": "system", "content": SYSTEM_MESSAGE},
        {"role": "user", "content": user_message},
    ]
    text = tokenizer.apply_chat_template(
        messages, tokenize=False, add_generation_prompt=True, enable_thinking=False
    )
    inputs = tokenizer(text, return_tensors="pt")
    return {
        "input_ids": inputs["input_ids"].squeeze(0),
        "attention_mask": inputs["attention_mask"].squeeze(0),
    }


# ── PyTorch Dataset ────────────────────────────────────────────────────────
class DecisionDataset(TorchDataset):
    def __init__(self, df, all_labels, tokenizer):
        self.items = []
        for _, row in tqdm(df.iterrows(), total=len(df), desc="Tokenizing"):
            encoded = tweet_to_decision(row["text"], all_labels, tokenizer)
            self.items.append({
                "input_ids": encoded["input_ids"],
                "attention_mask": encoded["attention_mask"],
                "labels": all_labels.index(row["negativereason"]),
            })

    def __len__(self):
        return len(self.items)

    def __getitem__(self, idx):
        return self.items[idx]


# ── Option Token IDs ───────────────────────────────────────────────────────
def get_option_ids(tokenizer, n_options: int) -> dict[str, int]:
    return {
        chr(65 + i): tokenizer.encode(chr(65 + i), add_special_tokens=False)[0]
        for i in range(n_options)
    }


# ── Prediction ─────────────────────────────────────────────────────────────
def make_pred(logits_last_token, option_ids):
    raw = {
        code: logits_last_token[tid].item()
        for code, tid in option_ids.items()
    }
    probs = softmax(list(raw.values()))
    prob_map = dict(zip(raw.keys(), probs))
    best = max(prob_map, key=prob_map.get)
    return best, prob_map


# ── Evaluation ─────────────────────────────────────────────────────────────
def evaluate(gt_indices, pred_indices, label_names):
    acc = accuracy_score(gt_indices, pred_indices)
    macro_f1 = f1_score(gt_indices, pred_indices, average="macro", zero_division=0)
    weighted_f1 = f1_score(gt_indices, pred_indices, average="weighted", zero_division=0)

    print(f"  Accuracy   : {acc*100:.1f}%")
    print(f"  Macro F1   : {macro_f1*100:.1f}%")
    print(f"  Weighted F1: {weighted_f1*100:.1f}%")
    print()
    print(classification_report(gt_indices, pred_indices, target_names=label_names, zero_division=0))

    cm = confusion_matrix(gt_indices, pred_indices)
    fig, ax = plt.subplots(figsize=(10, 8))
    ax.imshow(cm, cmap="Blues")
    ax.set_xticks(range(len(label_names)))
    ax.set_yticks(range(len(label_names)))
    ax.set_xticklabels(label_names, rotation=45, ha="right", fontsize=8)
    ax.set_yticklabels(label_names, fontsize=8)
    for i in range(len(label_names)):
        for j in range(len(label_names)):
            ax.text(j, i, str(cm[i, j]), ha="center", va="center", fontsize=7)
    ax.set_title("Confusion Matrix")
    ax.set_xlabel("Predicted")
    ax.set_ylabel("True")
    plt.tight_layout()
    plt.show()

    return {"accuracy": acc, "macro_f1": macro_f1, "weighted_f1": weighted_f1}


# ── Training ───────────────────────────────────────────────────────────────
def train(model, train_loader, option_ids, num_epochs=NUM_EPOCHS, lr=LR):
    interested_indices = torch.tensor(list(option_ids.values())).to(DEVICE)
    loss_fn = torch.nn.CrossEntropyLoss()
    optimizer = torch.optim.AdamW(model.parameters(), lr=lr)

    model.train()
    for epoch in range(num_epochs):
        pbar = tqdm(train_loader, desc=f"Epoch {epoch+1}/{num_epochs}")
        running_loss = 0.0

        for step, batch in enumerate(pbar):
            input_ids = batch["input_ids"].to(DEVICE)
            attention_mask = batch["attention_mask"].to(DEVICE)
            labels = batch["labels"].to(DEVICE)

            outputs = model(input_ids=input_ids, attention_mask=attention_mask)

            # Key: slice only option-token columns from last-token logits
            interested_logits = outputs.logits[:, -1, :][:, interested_indices]

            loss = loss_fn(interested_logits, labels)
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()

            running_loss += loss.item()
            if (step + 1) % 10 == 0:
                pbar.set_postfix(loss=running_loss / (step + 1))


def eval_loop(model, test_loader, option_ids, all_labels):
    model.eval()
    gt_all, pred_all = [], []

    with torch.no_grad():
        for batch in tqdm(test_loader, desc="Evaluating"):
            input_ids = batch["input_ids"].to(DEVICE)
            attention_mask = batch["attention_mask"].to(DEVICE)
            labels = batch["labels"]

            outputs = model(input_ids=input_ids, attention_mask=attention_mask)

            for i in range(input_ids.size(0)):
                pred_code, _ = make_pred(outputs.logits[i, -1, :], option_ids)
                pred_all.append(ord(pred_code) - 65)
                gt_all.append(labels[i].item())

    return evaluate(gt_all, pred_all, all_labels)


# ── Main ───────────────────────────────────────────────────────────────────
def main():
    # Load model
    tokenizer = AutoTokenizer.from_pretrained(MODEL_ID)
    model = AutoModelForCausalLM.from_pretrained(
        MODEL_ID, dtype=torch.bfloat16, device_map=DEVICE
    )

    # Load data
    train_df, test_df, all_labels = load_airline_dataset()
    print(f"Train: {len(train_df)}, Test: {len(test_df)}, Labels: {len(all_labels)}")

    option_ids = get_option_ids(tokenizer, len(all_labels))

    # Build datasets
    tokenizer.padding_side = "left"
    collator = DataCollatorWithPadding(
        tokenizer=tokenizer, padding=True, max_length=180, return_tensors="pt"
    )
    train_dataset = DecisionDataset(train_df, all_labels, tokenizer)
    test_dataset = DecisionDataset(test_df, all_labels, tokenizer)
    train_loader = DataLoader(train_dataset, batch_size=BATCH_SIZE, shuffle=True, collate_fn=collator)
    test_loader = DataLoader(test_dataset, batch_size=BATCH_SIZE, shuffle=False, collate_fn=collator)

    # Zero-shot eval
    print("\n── Zero-shot Evaluation ──")
    eval_loop(model, test_loader, option_ids, all_labels)

    # LoRA setup
    model.enable_input_require_grads()
    lora_config = LoraConfig(
        r=2,
        lora_alpha=4,
        target_modules=["q_proj", "v_proj", "in_proj_qkv"],
        lora_dropout=0.01,
        bias="none",
        task_type="CAUSAL_LM",
    )
    peft_model = get_peft_model(model, lora_config)
    peft_model.print_trainable_parameters()

    # Train
    print("\n── Training ──")
    train(peft_model, train_loader, option_ids)

    # Post-training eval
    print("\n── Post-LoRA Evaluation ──")
    eval_loop(peft_model, test_loader, option_ids, all_labels)

    # Save
    SAVE_DIR.mkdir(parents=True, exist_ok=True)
    peft_model.save_pretrained(str(SAVE_DIR))
    print(f"\nModel saved to {SAVE_DIR}")


if __name__ == "__main__":
    main()
