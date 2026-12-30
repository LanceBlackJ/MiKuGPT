import argparse
import json
import numpy as np
from pathlib import Path
from tokenizers import Tokenizer
from tqdm import tqdm
from config import GPTConfig

def parse():
    parser = argparse.ArgumentParser()
    parser.add_argument("--data_path", type=str, default=r"F:\minimind_dataset\sft_t2t_mini.jsonl")
    parser.add_argument("--tokenizer_path", type=str, default="./tokenizer.json")
    parser.add_argument("--save_dir", type=str, default="./sft_data")
    parser.add_argument("--val_ratio", type=float, default=0.01)
    return parser.parse_args()

def encode_conversation(conversations, tokenizer):
    bos_id = tokenizer.token_to_id("<|bos|>")
    eos_id = tokenizer.token_to_id("<|eos|>")
    input_ids = [bos_id]
    labels = [-100]
    for msg in conversations:
        role = msg["role"]
        content = msg["content"]
        if role not in ["system", "user", "assistant"]:
            return None
        if msg.get("tool_calls") or msg.get("tools"):
            return None
        pre = f"{role}:\n"
        pre_ids = tokenizer.encode(pre, add_special_tokens=False).ids
        content_ids = tokenizer.encode(content, add_special_tokens=False).ids
        input_ids.extend(pre_ids)
        input_ids.extend(content_ids)
        input_ids.append(eos_id)
        labels.extend([-100] * len(pre_ids))
        if role == "assistant" and content.strip():
            labels.extend(content_ids)
            labels.append(eos_id)
        else:
            labels.extend([-100] * (len(content_ids) + 1))
    return input_ids, labels

def make_example(input_ids, labels, block_size, pad_id):
    length = min(len(input_ids) - 1, block_size)
    targets = labels[1: length + 1]
    if all(token_id == -100 for token_id in targets):
        return None
    example = np.empty((2, block_size), dtype=np.int16)
    x, y = example
    x.fill(pad_id)
    y.fill(-100)
    x[:length] = input_ids[:length]
    y[:length] = targets
    return example

if __name__ == "__main__":
    args = parse()
    tokenizer = Tokenizer.from_file(args.tokenizer_path)
    pad_id = tokenizer.token_to_id("<|pad|>")
    block_size = GPTConfig.block_size
    save_dir = Path(args.save_dir)
    save_dir.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(42)
    prompt_split = {}
    with (
        open(args.data_path, "r", encoding="utf-8") as f,
        open(save_dir / "train.bin", "wb") as train_file,
        open(save_dir / "val.bin", "wb") as val_file
    ):
        for line in tqdm(f, desc="Preparing SFT data"):
            sample = json.loads(line)
            conversations = sample["conversations"]
            result = encode_conversation(conversations, tokenizer)
            if result is None:
                continue
            input_ids, labels = result
            example = make_example(input_ids, labels, block_size, pad_id)
            if example is None:
                continue
            prompt = next((msg["content"].strip() for msg in conversations if msg["role"] == "user"), None)
            if not prompt:
                continue
            if prompt not in prompt_split:
                prompt_split[prompt] = rng.random() < args.val_ratio
            if prompt_split[prompt]:
                example.tofile(val_file)
            else:
                example.tofile(train_file)
                
