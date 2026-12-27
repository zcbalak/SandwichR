from datasets import Dataset, DatasetDict
import json
from pathlib import Path

import argparse
parser = argparse.ArgumentParser()
parser.add_argument("--train", required=True)
parser.add_argument("--out_path", required=True)
args = parser.parse_args()
train = args.train
out_path = args.out_path
if (Path(out_path) / "test").exists():
    parser.error("Use a fresh output directory without a legacy test split.")


def make_dataset(file_path):
    """
    创建数据集，保留difficulty标签
    """
    dataset = {
        "messages": [],
        "difficulty": [],  # 新增：存储difficulty标签,
        "error_label":[]
    }
    
    with open(file_path, "r") as f:
        data_all = json.load(f)
    # describe_metadata_bydata(data_all)
    for i in range(len(data_all)):
        data = data_all[i]
        
        # 创建消息格式
        message = [
            {"role": "user", "content": data['original']},
            {"role": "assistant", "content": data['solution']}
        ]
        dataset["messages"].append(message)
        # print(data)
        if 'rollouts' in data:
        # 添加difficulty标签（从JSON中的label字段获取）
            difficulty = data['rollouts'].get('difficulty', 'unknown')  # 如果label字段不存在，默认为'unknown'
        else:
            difficulty = data.get('label', 'unknown') 
        dataset["error_label"].append(data['metadata']['label'])
        dataset["difficulty"].append(difficulty)
    
    return dataset

train_dataset = make_dataset(train)
train_dataset = Dataset.from_dict(train_dataset)
print(train_dataset)

dataset = DatasetDict({"train": train_dataset})
dataset.save_to_disk(out_path)
print(f"Saved GRPO training data from {train} to {out_path}")
