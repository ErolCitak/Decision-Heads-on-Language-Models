# Decision Heads on Language Models

Using a language model to **make a decision** rather than generate text: run one forward pass and turn internal signals into a probability over a set of options. No `generate()`, no output parsing.

This repository holds three standalone implementations of a decision head. The background and reasoning are in the article: [Decision Models: A new era of making decision with the help of Language Models](https://medium.com/@eroltak/decision-models-a-new-era-of-making-decision-with-the-help-of-language-models-d1e7a93c014c).

## Scripts

| Script | Approach | Backbone | What is trained |
|---|---|---|---|
| `lm_verbalizer.py` | Reads the option-letter logits from the LM head (`W_lm`) | `google/gemma-4-E2B-it` | Nothing (zero-shot) |
| `code_readout.py` | Same readout, with LoRA (r=2) on the backbone | `Qwen/Qwen3.5-0.8B` | LoRA adapters |
| `option_scoring.py` | Mean-pools each option's hidden-state span and scores it with a shared MLP | `Qwen/Qwen3.5-0.8B` (frozen) | MLP (131,329 params) |

`lm_verbalizer.py` is a single-question demo. It has no dataset, evaluation or saving step.

## Setup

```bash
python -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

Models and data are downloaded from the Hugging Face Hub on first run.

## Usage

```bash
python lm_verbalizer.py
python code_readout.py
python option_scoring.py
```

- `code_readout.py` and `option_scoring.py` set `DEVICE = "mps"` (Apple Silicon). Change it to `"cuda"` or `"cpu"` on other hardware. `lm_verbalizer.py` uses `device_map="auto"`.
- The training scripts show confusion matrices with `plt.show()`. In an interactive session, execution pauses until you close the window. `code_readout.py` does this once before training starts.

| Script | Saved to |
|---|---|
| `code_readout.py` | `tuned_models/code_readout_qwen35_epoch1/` |
| `option_scoring.py` | `tuned_models/option_scoring_mlp_epoch1.pt` |

## Data

[Twitter Airline Sentiment](https://huggingface.co/datasets/osanseviero/twitter-airline-sentiment), filtered to the 9,178 tweets that have a `negativereason` (10 classes). The split is 75% train / 25% test, stratified, with `random_state=42`.

## Results

Test-set accuracy with `Qwen/Qwen3.5-0.8B`:

| Setup | Script | Accuracy |
|---|---|---|
| Zero-shot letter readout (before LoRA) | `code_readout.py` | 34.7% |
| LoRA, 1 epoch | `code_readout.py` | **65.0%** |
| MLP option scoring, 1 epoch | `option_scoring.py` | 57.6% |

The zero-shot figure comes from the pre-training evaluation in `code_readout.py`, not from `lm_verbalizer.py`. The latter's demo question ("What is the capital of Türkiye?") gives 77.4% probability to the correct answer, which is a single example and not an accuracy.

Only the data split is seeded. Shuffling, dropout and MLP initialization are not, so trained results may vary between runs.

## Limitations

- **Option order is not tested.** The option-scoring MLP is shared across options, but the backbone is causal: each option's hidden states depend on the text before it, including earlier options. Permutation invariance is therefore not guaranteed. In the letter-readout scripts, each label also keeps the same letter in every training and test example.
- **Number of options.** The MLP's size does not depend on the number of options, but the scripts label options with `chr(65 + i)`, so more than 26 options would need a different labeling scheme.
- **Span offsets are approximated.** `option_scoring.py` shifts precomputed spans by the tweet's token count. This assumes the tweet tokenizes the same way alone and inside the prompt.
- **LoRA vs. MLP is not a head-only comparison.** The two setups differ in both the head and in what is trained.
- **Probabilities are uncalibrated.** Calibration (temperature scaling, ECE, confident error rate) is discussed in the article but not implemented here. The same applies to the video classification experiment and encoder backbones.
