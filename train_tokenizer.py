from tokenizers import Tokenizer, models, pre_tokenizers, decoders, trainers
import json
import argparse

tokenizer = Tokenizer(models.BPE())
tokenizer.pre_tokenizer = pre_tokenizers.ByteLevel(add_prefix_space=False)
tokenizer.decoder = decoders.ByteLevel()

trainer = trainers.BpeTrainer(
    vocab_size=12000,
    min_frequency=2,
    special_tokens=[
        '<|pad|>',
        '<|bos|>',
        '<|eos|>'
    ],
    initial_alphabet=pre_tokenizers.ByteLevel.alphabet(),
    show_progress=True
)

def parse():
    parser = argparse.ArgumentParser()
    parser.add_argument("--data_path", type=str, default=r"F:\minimind_dataset\pretrain_t2t_mini.jsonl")
    parser.add_argument("--save_path", type=str, default=r"./tokenizer.json")
    return parser.parse_args()

def read_text(path):
    with open(path, "r", encoding="utf-8") as f:
        for line in f:
            sample = json.loads(line)
            yield sample["text"]


if __name__ == "__main__":
    args = parse()
    texts = read_text(args.data_path)
    tokenizer.train_from_iterator(texts, trainer=trainer)
    print(f"词表大小：{tokenizer.get_vocab_size()}")
    tokenizer.save(args.save_path)
    print(f"保存至：{args.save_path}")

