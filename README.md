# Deep Learning Project 2 (Fall 2026): LoRA + GRPO for Arithmetic Reasoning

**Team:** Yun Zeng, _TODO: teammate full name_ · **Kaggle team:** _TODO_ · **Final Kaggle score:** _TODO public_ / _TODO private_

We adapt the frozen **Qwen2.5-0.5B-Instruct** with a **LoRA** adapter (540,672 trainable parameters, under the
1M cap) and train it with **Group Relative Policy Optimization (GRPO)** on integer arithmetic questions
(reinforcement learning with verifiable rewards). Inference uses a single greedy completion per question, at
most 128 new tokens, a fixed prompt template and the fixed `FINAL:` answer parser. No calculator or Python
arithmetic is used at inference.

## Results (validation set, 300 questions)

| Model | Overall | Easy | Medium | Hard | Trainable params | Training |
|---|---|---|---|---|---|---|
| Frozen base model, starter prompt (p0) | 46.67% | 95% | 42% | 3% | 0 | — |
| Starter GRPO baseline (150 steps) | 47.00% | 96% | 43% | 2% | 540,672 | 4.6 min |
| Frozen base model, our prompt (p7) | 95.67% | 100% | 100% | 87% | 0 | — |
| SFT only (self-distilled traces, p7) | 97.00% | 100% | 98% | 93% | 540,672 | 1.1 min |
| **Final: GRPO on DD × DD − DD (p7), seed 42** | **98.67%** | **100%** | **99%** | **97%** | **540,672** | 28 min |
| Same configuration, seed 7 | 98.67% | 100% | 99% | 97% | 540,672 | 28 min |

All runs used one NVIDIA Tesla T4 (Google Colab). Every evaluated run, with its full configuration, is logged in
[`results/results_A.csv`](results/results_A.csv) and [`results/results_B.csv`](results/results_B.csv). Each
run's adapter, training history, curves and validation predictions are in [`experiments/`](experiments/).

**Key ideas.** (1) Few-shot chat-turn prompting that splits only two-digit × two-digit products (prompt `p7`)
lifts the frozen model from 46.7% to 95.7%. (2) With that prompt, five of the six question templates are
already solved, so GRPO groups on them have zero reward variance and no gradient; we therefore train GRPO only
on the 300 training rows of the template `DD * DD - DD` (`train_ddmul.csv`), which lifts that template from
37/50 to 47/50. See the report for the full ablations (prompt, learning rate, data selection, pass-rate
filtering, reward, Dr. GRPO loss, LoRA placement, SFT warm start).

## Repository layout

```
baseline.py            CLI: train (GRPO), sft, sample (pass rates), predict (inference); extended from the starter code
reward.py              answer parser (unchanged), prompt templates p0-p9, rewards r0-r3, unit tests
requirements.txt       pinned dependencies
train.csv, validation.csv, test.csv   course-provided data
train_ddmul.csv        the 300 training rows matching "DD * DD - DD" (subset of train.csv), used by the final model
final/                 final adapter, run_config.json, history.json, stats.json, training curves,
                       validation predictions and submission.csv
experiments/           one folder per run (adapter, config, history, curves, validation predictions);
                       base_p*: frozen-model prompt evaluations; samples_*: pass-rate sampling;
                       00_starter_baseline/: the unmodified starter run and starter code
results/               results_A.csv, results_B.csv: one row per evaluated run with its full configuration
notebooks/experiments.ipynb           experiment notebook (template, run on Colab)
notebooks/experiments_A_outputs.ipynb same notebook with outputs: accuracy by difficulty, parameter counts, curves
notebooks/experiments_B.ipynb, B7_final_pipeline.ipynb   teammate's runs with outputs
```

## Setup

One CUDA GPU (we used a Tesla T4 on Colab; FP16 on T4/V100, BF16 on A100).

```bash
pip install -r requirements.txt
python reward.py        # parser, reward and prompt unit tests
```

## Reproduce the final model

```bash
python baseline.py train --output final_repro --data train_ddmul.csv --prompt p7 \
    --targets q_proj,v_proj --rank 8 --reward r0 \
    --steps 300 --lr 5e-5 --scheduler linear --num-generations 8 --batch 4 --grad-accum 4 \
    --max-completion-length 128 --temperature 0.9 --beta 0.02 --seed 42
```

All other options keep their defaults; the complete resolved configuration is in
[`final/run_config.json`](final/run_config.json). Training takes about 28 minutes on a T4 (1.6 GiB peak memory)
and prints the number of trainable parameters (540,672).

## Generate the Kaggle submission (exact inference script)

```bash
python baseline.py predict --adapter final/adapter --data test.csv --output final/submission.csv
# validation accuracy (overall and by difficulty):
python baseline.py predict --adapter final/adapter --data validation.csv --output final/validation.csv
```

`predict` reads the prompt (`p7`) from `final/adapter/run_config.json`, uses greedy decoding with at most 128
new tokens (with the repetition penalty of 1.1 from Qwen's generation config, as in the starter code), and never
uses the row ID or difficulty label.

## Final configuration

| Setting | Value |
|---|---|
| LoRA targets / rank / alpha | `q_proj`, `v_proj` / 8 / 16 (dropout 0) |
| Trainable parameters | 540,672 |
| Prompt | `p7`: system rules + six few-shot user/assistant turns; only two-digit × two-digit products are split (see `reward.py`) |
| Reward | `r0` (starter): 1.0 correct, 0.1 valid but wrong, 0.0 invalid |
| GRPO | group size 8, 300 steps, lr 5e-5 (linear decay, no warm-up), temperature 0.9, beta 0.02, 128 completion tokens, 4 completions per device × 4 accumulation steps |
| Training data | `train_ddmul.csv` (300 rows, 2 epochs) |
| GPU, training time, peak memory | Tesla T4, 1,694 s, 1.6 GiB |
| Seed | 42 (seed 7 gives the same validation accuracy) |

## Starter baseline

`experiments/00_starter_baseline/` holds the unmodified starter run (`starter_code/`), on a Tesla T4:
150 steps, rank 8 on q/v, G=4, 64 completion tokens, 276 s of training, 1.18 GiB peak memory.

## References and acknowledgements

- Shao et al., *DeepSeekMath: Pushing the Limits of Mathematical Reasoning in Open Language Models* (GRPO), 2024.
- Hu et al., *LoRA: Low-Rank Adaptation of Large Language Models*, ICLR 2022.
- Qwen Team, *Qwen2.5 Technical Report*, 2024.
- Liu et al., *Understanding R1-Zero-Like Training: A Critical Perspective* (Dr. GRPO), 2025.
- Hugging Face `transformers`, `peft` and `trl` libraries.
- Course starter code (`experiments/00_starter_baseline/starter_code/`; the parser and the starter prompt and
  reward are unchanged in `reward.py`).
- Code extensions (`baseline.py` modes and options, prompt and reward variants, notebook helpers) were written
  with the help of Claude (Anthropic), an AI coding assistant, and were reviewed and run by the team.
