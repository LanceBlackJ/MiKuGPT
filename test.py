import json

path = r"F:\minimind_dataset\pretrain_t2t_mini.jsonl"

with open(path, "r", encoding="utf-8") as f:
    for i in range(3):
        line = f.readline()
        sample = json.loads(line)
        text = sample["text"]
        print(f"样本 {i + 1}")
        print(f"字符数量：{len(text)}")
        print(text[:80])
        print("-" * 50)