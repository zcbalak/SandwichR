# Sandwich Reasoning: An Answer-Reasoning-Answer Approach for Low-Latency Query Correction

This is the official implementation code of the paper "Sandwich Reasoning: An Answer-Reasoning-Answer Approach for Low-Latency Query Correction".

## Project structure

```
SandwichR/
├── code/                          # Data processing and tool scripts
│   ├── reject_sampling.py        # reject sampling
│   ├── create_dataset.py          # dataset conversion, json->dataset
│   ├── format_reward.py          # format reward
│   ├── template_prompt.py        # prompt template
│   └── ...
├── data/                         # Three dataset directories
│   ├── ecom                      
│   ├── medical       
│   └── video         
├── src/                           # Core source code
│   └── open_r1/                  # Training and evaluating code
│       ├── rag_grpo_stage2.py    # GRPO training main script
│       ├── rewards.py            # Reward function
│       ├── conver_score.py       # F0.5 evaluation metric
│       └── ...
├── recipes/                       # training profiles
│   └── Qwen2.5-Qwen-1.5B-Instrcut/  # Model profile
├── datasets/                      # Train-only GRPO datasets (200 examples each)
├── SFT.sh                        # SFT Training script
├── GRPO.sh                      # GRPO Reinforcement Learning Training Script
├── inference.py                   # Inference evaluation code
└── readme.md                      
```

## requirements

- Python >= 3.8
- CUDA >= 11.4 
- PyTorch >= 2.0.0


## Data splits

GRPO uses only the `train` split. We evaluate checkpoints separately with
`inference.py`, using `data/<domain>/dev/dev_1k.json` for checkpoint selection
and `data/<domain>/test/test_1k.json` for final evaluation. The extra Arrow
split named `test` in earlier snapshots was unused and has been removed.

Each directory under `datasets/<domain>/` contains a prepared GRPO training
set. For `ecom/ans_last`, the prepared set and the corresponding training
JSON share only 1 of 200 query–target pairs. They are distinct selections.
Record which input you use. The original checkpoint's selection has not
been independently verified.

## Quick Start

```
cd SandwichR

# 1. SFT training
bash SFT.sh

# 2. Convert the released E-commerce SandwichR samples to a train-only dataset.
python code/create_dataset.py \
    --train data/ecom/train/easy200_for_ans_double_after_sft.json \
    --out_path datasets/rl_dataset

# 3. RL training
# Set dataset_name to datasets/rl_dataset and model_name_or_path to the
# merged SFT checkpoint in recipes/Qwen2.5-Qwen-1.5B-Instrcut/ans_double.yaml
bash GRPO.sh

# 4. Evaluate a checkpoint on dev. Replace output/grpo_model with its path.
python inference.py \
    --model_path output/grpo_model \
    --input_json data/ecom/dev/dev_1k.json \
    --filetype ecom \
    --prompt_type ans_double
```


## Reference
The SandwichR is built based on the following project:
- [openr1](https://github.com/huggingface/open-r1)
- [LlamaFactory](https://github.com/hiyouga/LlamaFactory)