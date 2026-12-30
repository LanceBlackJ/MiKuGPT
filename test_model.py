import torch

from config import GPTConfig
from model import MiKuGPT


def main():
    config = GPTConfig()
    model = MiKuGPT(config)

    # 1. 统计模型参数量
    total_params = sum(p.numel() for p in model.parameters())

    print(model)
    print(f"Total parameters: {total_params:,}")
    print(f"Model size: {total_params / 1e6:.2f}M")

    # 2. 构造随机训练数据
    B, T = 2, 16

    tokens = torch.randint(3, config.vocab_size, (B, T + 1))

    input_ids = tokens[:, :-1]
    targets = tokens[:, 1:]

    print(f"Input shape: {input_ids.shape}")
    print(f"Target shape: {targets.shape}")

    # 3. 测试前向传播
    model.train()

    logits, loss = model(input_ids, targets)

    print(f"Logits shape: {logits.shape}")
    print(f"Loss: {loss.item():.4f}")

    # 4. 测试反向传播
    loss.backward()

    grad = model.blocks[0].attn.qkv.weight.grad

    print(f"Gradient shape: {grad.shape}")
    print(f"Gradient norm: {grad.norm().item():.6f}")

    # 5. 测试自回归生成
    model.eval()

    prompt = input_ids[:1, :5]

    output = model.generate(
        input_ids=prompt,
        max_new_tokens=10,
        temperature=0.8,
        top_k=50,
        top_p=0.9
    )

    print(f"Prompt: {prompt}")
    print(f"Output: {output}")
    print(f"Output shape: {output.shape}")


if __name__ == "__main__":
    main()