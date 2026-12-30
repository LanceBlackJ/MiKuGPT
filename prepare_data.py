import argparse
import json
import numpy as np
from pathlib import Path
from tokenizers import Tokenizer
from tqdm import tqdm

def parse():
    parser = argparse.ArgumentParser()
    parser.add_argument("--data_path", type=str, default=r"F:\minimind_dataset\pretrain_t2t_mini.jsonl")
    parser.add_argument("--tokenizer_path", type=str, default="./tokenizer.json")
    parser.add_argument("--save_dir", type=str, default="./data")
    parser.add_argument("--val_ratio", type=float, default=0.01)
    parser.add_argument("--batch_size", type=int, default=1000)
    return parser.parse_args()

def encode_batch(texts, tokenizer, eos_id):
    encodings = tokenizer.encode_batch(texts, add_special_tokens=False)
    token_ids = []
    for encoding in encodings:
        token_ids.extend(encoding.ids)
        token_ids.append(eos_id)
    return np.array(token_ids, dtype=np.uint16)

if __name__ == "__main__":
    args = parse()
    tokenizer = Tokenizer.from_file(args.tokenizer_path)
    eos_id = tokenizer.token_to_id("<|eos|>")
    save_dir = Path(args.save_dir)
    save_dir.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(42)
    train_batch = []
    val_batch = []
    with (
        open(args.data_path, "r", encoding="utf-8") as f,
        open(save_dir / "train.bin", "wb") as train_file,
        open(save_dir / "val.bin", "wb") as val_file
    ):
        for line in tqdm(f, desc="Tokenizing"):
            text = json.loads(line)["text"]
            if rng.random() < args.val_ratio:
                batch = val_batch
                out_file = val_file
            else:
                batch = train_batch
                out_file = train_file
            batch.append(text)
            if len(batch) >= args.batch_size:
                tokens = encode_batch(batch, tokenizer, eos_id)
                tokens.tofile(out_file)
                batch.clear()
        if train_batch:
            tokens = encode_batch(train_batch, tokenizer, eos_id)
            tokens.tofile(train_file)
        if val_batch:
            tokens = encode_batch(val_batch, tokenizer, eos_id)
            tokens.tofile(val_file)


