# DiCo-NLI: entailment detection with classical, encoder and decoder models

Code for the experiments on the DiCo-NLI dataset. Each pair of phrases gets one of four labels:
`EQUIVALENCE`, `FORWARD_ENTAILMENT`, `BACKWARD_ENTAILMENT` or `NEGATIVE_OTHER`.
Models are scored on Weighted F1, SoftCons and HardCons.

## Structure

| Folder | Contents |
|---|---|
| `data/` | Train, dev and test data. `make_subsets.py` creates the 25/50/75% training subsets. |
| `baseline/` | Classical models (Naive Bayes, SVM, Random Forest, ...) with bag-of-words / TF-IDF features. |
| `encoder-models/` | Finetuning BERT, RoBERTa and ModernBERT, including a grid search. |
| `decoder-models/` | LoRA finetuning of generative models (Qwen, Mistral, Llama, Gemma) and a zero-shot baseline. |
| `data-size/` | LoRA finetuning of Llama 3.x (1B, 3B, 8B) on 0/25/50/75/100% of the training data. |

## Setup

```bash
python -m venv venv
source venv/bin/activate
pip install torch transformers peft datasets scikit-learn numpy matplotlib
```

Gated models (Llama, Gemma) need a Hugging Face token. Copy `.ENV.example` to `.ENV` and fill in `HF_TOKEN`.

## Running

The `.sh` files are SLURM job scripts (written for the Hábrók cluster). They can also be read as examples of how to call the Python scripts.

```bash
# Classical baseline
python baseline/train.py --test

# Encoder models
cd encoder-models
python train.py --test
sbatch grid_search.sh          # grid search
python collect_results.py      # collect grid results into a CSV

# Decoder models (LoRA)
cd decoder-models
python lora_baseline.py --model Qwen/Qwen3.5-0.8B --test   # zero-shot
python lora.py --model Qwen/Qwen3.5-0.8B --epochs 3        # LoRA finetuning
sbatch lora_grid_search.sh                                 # grid search

# Data-size experiment
python data/make_subsets.py
cd data-size
sbatch data_size.sh
```

Use `--help` on any script to see all options.
