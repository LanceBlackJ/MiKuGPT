import argparse
import json
import numpy as np
from pathlib import Path
from tokenizers import Tokenizer
from tqdm import tqdm
from config import GPTConfig
from prepare_sft import encode_conversation, make_example

def parse():
    parser = argparse.ArgumentParser()
    parser.add_argument("--data_path", type=str, default=r"F:\minimind_dataset\dpo.jsonl")
    parser.add_argument("--tokenizer_path", type=str, default="./tokenizer.json")
    parser.add_argument("--save_dir", type=str, default="./dpo_data")
    parser.add_argument("--val_ratio", type=float, default=0.01)
    return parser.parse_args()

def encode_preference(sample, tokenizer, block_size, pad_id):
    chosen = sample["chosen"]
    rejected = sample["rejected"]
    if chosen[-1]["content"].strip() == rejected[-1]["content"].strip():
        return None
    chosen_result = encode_conversation(chosen, tokenizer)
    rejected_result = encode_conversation(rejected, tokenizer)
    if chosen_result is None or rejected_result is None:
        return None
    chosen_ids, chosen_labels = chosen_result
    rejected_ids, rejected_labels = rejected_result
    if max(len(chosen_ids), len(rejected_ids)) > block_size + 1:
        return None
    chosen_example = make_example(chosen_ids, chosen_labels, block_size, pad_id)
    rejected_example = make_example(rejected_ids, rejected_labels, block_size, pad_id)
    if chosen_example is None or rejected_example is None:
        return None
    example = np.stack([chosen_example, rejected_example], axis=0)
    return example

if __name__ == "__main__":
    args = parse()
    tokenizer = Tokenizer.from_file(args.tokenizer_path)
    pad_id = tokenizer.token_to_id("<|pad|>")
    block_size = GPTConfig().block_size
    save_dir = Path(args.save_dir)
    save_dir.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(42)
    train_count = 0
    val_count = 0
    skip_count = 0
    prompt_split = {}
    with (
        open(args.data_path, "r", encoding="utf-8") as f,
        open(save_dir / "train.bin", "wb") as train_file,
        open(save_dir / "val.bin", "wb") as val_file
    ):
        for line in tqdm(f, desc="Preparing DPO data"):
            sample = json.loads(line)
            example = encode_preference(sample, tokenizer, block_size, pad_id)
            if example is None:
                skip_count += 1
                continue
            prompt = sample["chosen"][0]["content"].strip()
            if prompt not in prompt_split:
                prompt_split[prompt] = rng.random() < args.val_ratio
            if prompt_split[prompt]:
                example.tofile(val_file)
                val_count += 1
            else:
                example.tofile(train_file)
                train_count += 1
    total_count = train_count + val_count + skip_count
    print(f"Total samples: {total_count}")
    print(f"Train samples: {train_count}")
    print(f"Validation samples: {val_count}")
    print(f"Skipped samples: {skip_count}")
    print(f"Skip ratio: {skip_count / total_count * 100:.2f}%")