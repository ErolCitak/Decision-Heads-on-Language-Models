"""
LM Verbalizer — Zero-shot Decision Head

Reads option-token logits directly from a frozen LM head (W_lm).
No training, no new parameters. The pretrained weight matrix already
encodes token semantics: we just read the rows for A, B, C, D, ...

Model : google/gemma-4-E2B-it (or any decoder-only LM)
Result: 77.4% on a single multiple-choice question (Turkey capital)
"""

import math
import torch
from transformers import AutoProcessor, AutoModelForMultimodalLM


# ── Config ─────────────────────────────────────────────────────────────────
MODEL_ID = "google/gemma-4-E2B-it"
DEVICE = "mps"


# ── Model Loading ──────────────────────────────────────────────────────────
def load_model(model_id: str = MODEL_ID):
    processor = AutoProcessor.from_pretrained(model_id)
    model = AutoModelForMultimodalLM.from_pretrained(
        model_id, dtype=torch.bfloat16, device_map="auto"
    )
    return processor, model


# ── Numerically Stable Softmax ─────────────────────────────────────────────
def softmax(logits: list[float], epsilon: float = 1e-12) -> list[float]:
    max_logit = max(logits)
    exp_logits = [math.exp(logit - max_logit) for logit in logits]
    denominator = sum(exp_logits) + epsilon
    return [value / denominator for value in exp_logits]


# ── Tokenize Input ─────────────────────────────────────────────────────────
def tokenize(
    processor,
    model,
    user_message: str,
    system_message: str,
) -> dict:
    messages = [
        {"role": "system", "content": [{"type": "text", "text": system_message}]},
        {"role": "user", "content": [{"type": "text", "text": user_message}]},
    ]
    inputs = processor.apply_chat_template(
        messages,
        add_generation_prompt=True,
        tokenize=True,
        return_dict=True,
        return_tensors="pt",
    ).to(model.device)
    return inputs


# ── Extract Option Probabilities ───────────────────────────────────────────
def get_option_probabilities(
    processor,
    model,
    user_message: str,
    system_message: str,
    option_labels: list[str],
) -> dict[str, float]:
    """
    Forward-pass through the model, read logits at option-token positions
    (A, B, C, ...), apply softmax → calibrated-ish probabilities.

    Returns: {"A": 0.126, "B": 0.086, "C": 0.014, "D": 0.774}
    """
    inputs = tokenize(processor, model, user_message, system_message)

    with torch.no_grad():
        outputs = model(**inputs)

    # Option token IDs
    option_codes = [chr(65 + i) for i in range(len(option_labels))]
    option_ids = {
        code: processor.tokenizer.encode(code, add_special_tokens=False)[0]
        for code in option_codes
    }

    # Read last-token logits at option positions
    last_logits = outputs.logits[0, -1, :]
    raw_logits = [last_logits[option_ids[code]].item() for code in option_codes]
    probs = softmax(raw_logits)

    return dict(zip(option_codes, probs))


# ── Demo ───────────────────────────────────────────────────────────────────
def main():
    processor, model = load_model()

    system_message = (
        "Read the text and options. "
        "Then only return the code of the best option."
    )
    user_message = (
        "What is the capital of Türkiye?\n\n"
        "Options:\n"
        "A: Izmir\n"
        "B: Istanbul\n"
        "C: Bursa\n"
        "D: Ankara\n"
    )
    option_labels = ["Izmir", "Istanbul", "Bursa", "Ankara"]

    probs = get_option_probabilities(
        processor, model, user_message, system_message, option_labels
    )

    print("=" * 50)
    print("LM Verbalizer — Zero-shot Prediction")
    print("=" * 50)
    for code, prob in probs.items():
        idx = ord(code) - 65
        bar = "█" * int(prob * 30)
        print(f"  {code}: {option_labels[idx]:<12} {prob*100:5.1f}%  {bar}")

    best = max(probs, key=probs.get)
    print(f"\n  → Prediction: {best} ({option_labels[ord(best)-65]})")


if __name__ == "__main__":
    main()