# Data-size experiment

Research question: how do the amount of training data and the model size affect
performance on DiCo-NLI, and what is the trade-off with energy consumption?

## Setup

- One model family, 3 sizes: Llama-3.2-1B-Instruct, Llama-3.2-3B-Instruct,
  Llama-3.1-8B-Instruct (same prompt and LoRA setup for all three)
- Training data: 0% (prompting only), 25%, 50%, 75%, 100%
- Subsets: `../data/train_{25,50,75}/train.csv`, made with `../data/make_subsets.py`
  (seed 42, sampled per pair, nested 25 ⊂ 50 ⊂ 75)
- Dev and test sets are the same for every run
- One seed (42), no repeated runs
- Hyperparameters for all three models: lr 1e-4, LoRA rank 16, 3 epochs, batch size 8
  (best setting of Llama-3.1-8B in the LoRA grid search, 85.4 dev F1)

## Runs

|            | 0% | 25% | 50% | 75% | 100% |
|------------|----|-----|-----|-----|------|
| Llama 1B   |    |     |     |     |      |
| Llama 3B   |    |     |     |     |      |
| Llama 8B   |    |     |     |     |      |

## Measured per run

- Weighted F1, SoftCons, HardCons (dev and test), after every epoch

## Files

- `data_size.py`: LoRA finetuning, same setup as `decoder-models/lora.py`;
  `--zero_shot` skips training (the 0% setting)
- `data_size.sh`: Slurm array job, 15 tasks (3 models x 0/25/50/75/100%)
- `predictions/`: prediction files per run
- `logs/`: Slurm output and error logs
