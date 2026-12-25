"""
Option Scoring — Learned MLP Decision Head

Extracts hidden-state spans for each option text, mean-pools them,
and feeds into a shared MLP (Linear → ReLU → Linear → score).
Backbone is fully frozen; only the MLP (131K params) is trained.

Key advantage over code_readout: does NOT rely on W_lm, so it
supports unlimited options and is permutation-invariant.

Model   : Qwen/Qwen3.5-0.8B (frozen)
Dataset : Twitter Airline Sentiment (10 classes, 9178 rows)
Result  : 1 epoch → 57.6% accuracy (131K trainable params)
"""

import math
from pathlib import Path

import torch
import torch.nn as nn
from torch.utils.data import Dataset as TorchDataset, DataLoader
from tqdm import tqdm
from datasets import load_dataset
from transformers import AutoTokenizer, AutoModelForCausalLM
from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score, f1_score, confusion_matrix, classification_report
import matplotlib.pyplot as plt


# ── Config ─────────────────────────────────────────────────────────────────
MODEL_ID = "Qwen/Qwen3.5-0.8B"
DEVICE = "mps"
BATCH_SIZE = 4
NUM_EPOCHS = 1
LR = 1e-3
RANDOM_STATE = 42
SAVE_PATH = Path("tuned_models/option_scoring_mlp_epoch1.pt")

SYSTEM_MESSAGE = "Read the text and options. Then only return the code of the best option."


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


# ── Span Precomputation ───────────────────────────────────────────────────
# Compute option token spans once with a dummy tweet, then adjust
# per-example by the token-count difference. O(1) per tweet instead
# of running offset_mapping every time (28min → 5sec).

def precompute_relative_spans(tokenizer, all_labels):
    dummy_tweet = "DUMMY"
    options_str = "\n".join(f"{chr(65+i)}: {l}" for i, l in enumerate(all_labels))
    user_message = (
        f"Tweet text:\n{dummy_tweet}\n\n"
        f"Question:\nWhat is the reason of this negative tweet text?\n\n"
        f"Options:\n{options_str}"
    )
    messages = [
        {"role": "system", "content": SYSTEM_MESSAGE},
        {"role": "user", "content": user_message},
    ]
    full_text = tokenizer.apply_chat_template(
        messages, tokenize=False, add_generation_prompt=True, enable_thinking=False
    )
    enc = tokenizer(full_text, return_offsets_mapping=True)
    offsets = enc["offset_mapping"]
    token_ids = enc["input_ids"]

    # Locate each option's character start in the full text
    option_char_starts = [
        full_text.find(f"{chr(65+i)}: {label}")
        for i, label in enumerate(all_labels)
    ]

    # Map character positions → token indices
    option_token_starts = []
    for cs in option_char_starts:
        idx = next(i for i, (s, e) in enumerate(offsets) if s <= cs < e)
        option_token_starts.append(idx)

    # End boundaries: next option start, or <|im_end|> for the last one
    im_end_id = tokenizer.encode("<|im_end|>", add_special_tokens=False)[0]
    im_end_pos = max(i for i, tid in enumerate(token_ids) if tid == im_end_id)
    option_token_ends = [
        option_token_starts[i + 1] if i + 1 < len(option_token_starts) else im_end_pos
        for i in range(len(option_token_starts))
    ]

    # Options block start = first option's token position
    block_start = option_token_starts[0]
    relative_spans = [
        (s - block_start, e - block_start)
        for s, e in zip(option_token_starts, option_token_ends)
    ]

    dummy_token_count = len(tokenizer.encode(dummy_tweet, add_special_tokens=False))

    return relative_spans, block_start, dummy_token_count


# ── Fast Per-Tweet Input Generation ────────────────────────────────────────
def generate_input_fast(
    tweet_text, all_labels, tokenizer, relative_spans, block_start, dummy_token_count
):
    options_str = "\n".join(f"{chr(65+i)}: {l}" for i, l in enumerate(all_labels))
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

    tweet_token_count = len(tokenizer.encode(tweet_text, add_special_tokens=False))
    offset = tweet_token_count - dummy_token_count

    option_spans = [
        (s + block_start + offset, e + block_start + offset)
        for s, e in relative_spans
    ]

    return {
        "input_ids": inputs["input_ids"].squeeze(0),
        "attention_mask": inputs["attention_mask"].squeeze(0),
        "option_spans": option_spans,
    }


# ── PyTorch Dataset ────────────────────────────────────────────────────────
class OptionScoringDataset(TorchDataset):
    def __init__(self, df, all_labels, tokenizer, relative_spans, block_start, dummy_tc):
        self.items = []
        for _, row in tqdm(df.iterrows(), total=len(df), desc="Tokenizing"):
            encoded = generate_input_fast(
                row["text"], all_labels, tokenizer,
                relative_spans, block_start, dummy_tc
            )
            self.items.append({
                "input_ids": encoded["input_ids"],
                "attention_mask": encoded["attention_mask"],
                "option_spans": encoded["option_spans"],
                "labels": all_labels.index(row["negativereason"]),
            })

    def __len__(self):
        return len(self.items)

    def __getitem__(self, idx):
        return self.items[idx]


# ── Custom Collator (left-pad + span offset correction) ────────────────────
def option_scoring_collate_fn(batch):
    max_len = max(item["input_ids"].size(0) for item in batch)

    input_ids_list = []
    attention_mask_list = []
    all_spans = []
    labels = []

    for item in batch:
        seq_len = item["input_ids"].size(0)
        pad_amount = max_len - seq_len

        # Left-pad
        input_ids_list.append(
            torch.cat([torch.zeros(pad_amount, dtype=torch.long), item["input_ids"]])
        )
        attention_mask_list.append(
            torch.cat([torch.zeros(pad_amount, dtype=torch.long), item["attention_mask"]])
        )

        # Adjust spans by padding offset
        adjusted = [(s + pad_amount, e + pad_amount) for s, e in item["option_spans"]]
        all_spans.append(adjusted)
        labels.append(item["labels"])

    return {
        "input_ids": torch.stack(input_ids_list),
        "attention_mask": torch.stack(attention_mask_list),
        "option_spans": all_spans,
        "labels": torch.tensor(labels, dtype=torch.long),
    }


# ── Option Scoring MLP ────────────────────────────────────────────────────
class OptionScoringMLP(nn.Module):
    def __init__(self, input_size: int, hidden_size: int = 128, output_size: int = 1):
        super().__init__()
        self.linear_1 = nn.Linear(input_size, hidden_size, dtype=torch.bfloat16)
        self.linear_2 = nn.Linear(hidden_size, output_size, dtype=torch.bfloat16)

    def forward(self, x):
        x = self.linear_1(x)
        x = torch.relu(x)
        x = self.linear_2(x)
        return x.squeeze(-1)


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
    plt.tight_layout()
    plt.show()

    return {"accuracy": acc, "macro_f1": macro_f1, "weighted_f1": weighted_f1}


# ── Training ───────────────────────────────────────────────────────────────
def train(backbone, mlp_head, train_loader, num_options, hidden_size, num_epochs=NUM_EPOCHS, lr=LR):
    loss_fn = nn.CrossEntropyLoss()
    optimizer = torch.optim.AdamW(mlp_head.parameters(), lr=lr)

    mlp_head.train()
    for epoch in range(num_epochs):
        pbar = tqdm(train_loader, desc=f"Epoch {epoch+1}/{num_epochs}")
        running_loss = 0.0

        for step, batch in enumerate(pbar):
            input_ids = batch["input_ids"].to(DEVICE)
            attention_mask = batch["attention_mask"].to(DEVICE)
            labels = batch["labels"].to(DEVICE)
            option_spans = batch["option_spans"]
            B = input_ids.size(0)

            with torch.no_grad():
                hidden_states = backbone(
                    input_ids=input_ids,
                    attention_mask=attention_mask,
                    output_hidden_states=True,
                ).hidden_states[-1]

            # Mean-pool each option's hidden span
            pooled = torch.empty(
                (B, num_options, hidden_size), dtype=torch.bfloat16, device=DEVICE
            )
            for i in range(B):
                for j, (s, e) in enumerate(option_spans[i]):
                    pooled[i, j, :] = hidden_states[i, s:e, :].mean(dim=0)

            scores = mlp_head(pooled)  # [B, num_options]
            loss = loss_fn(scores, labels)
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()

            running_loss += loss.item()
            if (step + 1) % 10 == 0:
                pbar.set_postfix(loss=running_loss / (step + 1))


def eval_loop(backbone, mlp_head, test_loader, num_options, hidden_size, all_labels):
    mlp_head.eval()
    gt_all, pred_all = [], []

    with torch.no_grad():
        for batch in tqdm(test_loader, desc="Evaluating"):
            input_ids = batch["input_ids"].to(DEVICE)
            attention_mask = batch["attention_mask"].to(DEVICE)
            labels = batch["labels"]
            option_spans = batch["option_spans"]
            B = input_ids.size(0)

            hidden_states = backbone(
                input_ids=input_ids,
                attention_mask=attention_mask,
                output_hidden_states=True,
            ).hidden_states[-1]

            pooled = torch.empty(
                (B, num_options, hidden_size), dtype=torch.bfloat16, device=DEVICE
            )
            for i in range(B):
                for j, (s, e) in enumerate(option_spans[i]):
                    pooled[i, j, :] = hidden_states[i, s:e, :].mean(dim=0)

            scores = mlp_head(pooled)
            preds = scores.argmax(dim=-1)
            pred_all.extend(preds.cpu().tolist())
            gt_all.extend(labels.tolist())

    return evaluate(gt_all, pred_all, all_labels)


# ── Main ───────────────────────────────────────────────────────────────────
def main():
    # Load model (frozen backbone)
    tokenizer = AutoTokenizer.from_pretrained(MODEL_ID)
    backbone = AutoModelForCausalLM.from_pretrained(
        MODEL_ID, dtype=torch.bfloat16, device_map=DEVICE
    )
    for param in backbone.parameters():
        param.requires_grad = False

    hidden_size = backbone.config.hidden_size

    # Load data
    train_df, test_df, all_labels = load_airline_dataset()
    num_options = len(all_labels)
    print(f"Train: {len(train_df)}, Test: {len(test_df)}, Labels: {num_options}")

    # Precompute relative spans
    relative_spans, block_start, dummy_tc = precompute_relative_spans(tokenizer, all_labels)
    print(f"Relative spans: {relative_spans}")

    # Build datasets
    tokenizer.padding_side = "left"
    train_dataset = OptionScoringDataset(train_df, all_labels, tokenizer, relative_spans, block_start, dummy_tc)
    test_dataset = OptionScoringDataset(test_df, all_labels, tokenizer, relative_spans, block_start, dummy_tc)
    train_loader = DataLoader(train_dataset, batch_size=BATCH_SIZE, shuffle=True, collate_fn=option_scoring_collate_fn)
    test_loader = DataLoader(test_dataset, batch_size=BATCH_SIZE, shuffle=False, collate_fn=option_scoring_collate_fn)

    # Init MLP head
    mlp_head = OptionScoringMLP(input_size=hidden_size, hidden_size=128, output_size=1).to(DEVICE)
    total_params = sum(p.numel() for p in mlp_head.parameters() if p.requires_grad)
    print(f"Trainable MLP params: {total_params:,}")

    # Train
    print("\n── Training ──")
    train(backbone, mlp_head, train_loader, num_options, hidden_size)

    # Evaluate
    print("\n── Post-Training Evaluation ──")
    eval_loop(backbone, mlp_head, test_loader, num_options, hidden_size, all_labels)

    # Save
    SAVE_PATH.parent.mkdir(parents=True, exist_ok=True)
    torch.save(mlp_head.state_dict(), str(SAVE_PATH))
    print(f"\nMLP head saved to {SAVE_PATH}")


if __name__ == "__main__":
    main()
