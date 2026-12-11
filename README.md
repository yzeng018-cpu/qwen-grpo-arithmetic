# Deep Learning Project 2 (Fall 2026): LoRA + GRPO for Arithmetic Reasoning

**Team:** _TODO: names_ · **Kaggle team:** _TODO_ · **Final Kaggle score:** _TODO (public / private)_

We adapt the frozen **Qwen2.5-0.5B-Instruct** with **LoRA** (≤ 1M trainable parameters) and train it with
**Group Relative Policy Optimization (GRPO)** on integer arithmetic questions (reinforcement learning with
verifiable rewards). Inference uses a single greedy completion per question, at most 128 new tokens, a fixed
prompt template and the fixed `FINAL:` answer parser. No calculator or Python arithmetic is used at inference.

## Results (validation set, 300 questions)

| Model | Overall | Easy | Medium | Hard | Trainable params |
|---|---|---|---|---|---|
| Frozen base model (starter prompt) | 46.7% | 95.0% | 42.0% | 3.0% | 0 |
| Starter GRPO baseline (150 steps) | 47.0% | 96.0% | 43.0% | 2.0% | 540,672 |
| _TODO: SFT only (if used)_ | | | | | |
| **_TODO: final method_** | | | | | |

The full log of every experiment is in [`results/`](results/) (one row per evaluation, with its full configuration).

## Repository layout

```
baseline.py            training (GRPO / SFT), sampling and inference CLI; extended from the course starter code
reward.py              answer parser (unchanged), prompt templates p0-p4, rewards r0-r3
requirements.txt       pinned dependencies
train.csv, validation.csv, test.csv   course-provided data
notebooks/experiments.ipynb           all experiments, with outputs (accuracy, parameter counts, training curves)
results/               results_A.csv, results_B.csv: one row per evaluated run
experiments/00_starter_baseline/      starter GRPO run: adapter, logs, predictions, starter code
final/                 final adapter, run_config.json, logs, submission.csv
```

## Setup

Single CUDA GPU (we used: _TODO, e.g. Tesla T4 on Colab_). FP16 on T4/V100, BF16 on A100.

```bash
pip install -r requirements.txt
python reward.py        # parser and reward unit tests
```

## Reproduce the final model

_TODO: paste the exact command from the final run (it is also stored in `final/run_config.json`)._

```bash
python baseline.py train --output final --prompt TODO --steps TODO --num-generations TODO \
    --batch TODO --grad-accum TODO --max-completion-length 128 --reward TODO \
    --targets TODO --rank TODO --lr TODO --seed 42
```

## Generate the Kaggle submission (exact inference script)

```bash
python baseline.py predict --adapter final/adapter --data test.csv --output final/submission.csv
# validation accuracy (overall and by difficulty):
python baseline.py predict --adapter final/adapter --data validation.csv --output final/validation.csv
```

`predict` reads the prompt from `final/adapter/run_config.json`, uses greedy decoding and at most 128 new
tokens, and never uses the row ID or difficulty label. _TODO: add `--repetition-penalty 1.0` here if that is
what the final submission used._

## Final configuration

| Setting | Value |
|---|---|
| LoRA targets / rank / alpha | _TODO_ |
| Trainable parameters | _TODO_ |
| Prompt | _TODO_ |
| Reward | _TODO_ |
| GRPO: group size, steps, lr, temperature, beta | _TODO_ |
| Training data | _TODO (all / pass-rate filtered / curriculum)_ |
| GPU, training time, peak memory | _TODO_ |
| Seed | 42 |

## Starter baseline

`experiments/00_starter_baseline/` holds the unmodified starter run (`starter_code/`), on a Tesla T4:
150 steps, rank 8 on q/v, G=4, 64 completion tokens, 276 s of training, 1.18 GiB peak memory.

## References and acknowledgements

- Shao et al., *DeepSeekMath: Pushing the Limits of Mathematical Reasoning in Open Language Models* (GRPO), 2024.
- Hu et al., *LoRA: Low-Rank Adaptation of Large Language Models*, 2021.
- Qwen Team, *Qwen2.5 Technical Report*, 2024.
- Hugging Face `transformers`, `peft` and `trl` libraries.
- Course starter code (`starter_code/`, unchanged parser and starter prompt/reward).
- Code extensions (`baseline.py` modes and options, prompt and reward variants, notebook helpers) were written
  with the help of Claude (Anthropic), an AI coding assistant, and were reviewed and run by the team.
