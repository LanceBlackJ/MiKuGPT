# MiKuGPT

[在魔搭 ModelScope 下载 MiKuGPT-25M 权重和分词器](https://modelscope.cn/models/LanceJ/MiKuGPT-25M)

用 PyTorch 从零实现并训练了一个 **25.45M 参数的中文 GPT**。这个项目记录了从训练分词器、预训练到指令微调和偏好对齐的完整过程，最后用同一套对话脚本测试不同阶段的模型。

模型采用 Decoder-only Transformer，共 6 层，每层 8 个注意力头，隐藏维度为 512，上下文长度为 768 个 Token。输入嵌入层和输出层共享权重。训练使用单张 RTX 3090（24 GB）和 BF16 混合精度。

## 复现过程

训练数据来自 [MiniMind 数据集](https://www.modelscope.cn/datasets/gongjy/minimind_dataset)。先用 `train_tokenizer.py` 在全部预训练语料上训练 Byte-level BPE 分词器，得到 12,000 个词元。再用 `prepare_data.py` 将文本编码为 Token ID，在样本之间插入 EOS，按 99:1 划分训练集和验证集。训练集约有 2.70 亿个 Token。

| 阶段 | 数据文件 | 训练内容 | 轮数 | 最佳验证损失 |
| --- | --- | --- | ---: | ---: |
| 预训练 | `pretrain_t2t_mini.jsonl` | 从随机初始化开始，预测下一个 Token | 2 | 2.7112 |
| SFT | `sft_t2t_mini.jsonl` | 用多轮对话微调，只对助手回答及其结束符计算损失 | 1 | 2.1752 |
| LoRA | `lora_medical.jsonl` | 冻结原模型，在注意力层的 QKV 投影上训练 98,304 个参数 | 3 | 2.2895 |
| DPO | `dpo.jsonl` | 用同一问题下的偏好回答和非偏好回答进行对齐 | 1 | 0.6160 |

**LoRA 和 DPO 是两个独立实验**，都从 SFT 的最佳权重开始。DPO 模型在 133 对验证样本上的偏好准确率为 63.16%。这个指标只衡量回答偏好，各阶段的验证损失也不能直接横向比较。

## 下载模型

在项目根目录运行以下命令，从魔搭下载预训练、SFT、医疗 LoRA 和 DPO 权重以及分词器。文件会按下方推理命令使用的目录结构保存。

```bash
python -m pip install modelscope-hub
ms-hub download LanceJ/MiKuGPT-25M checkpoints/best.pt sft_checkpoints/best.pt lora_checkpoints/best.pt dpo_checkpoints/best.pt tokenizer.json --local-dir .
```

## 本地对话

任选一条命令运行。医疗 LoRA 需要同时加载 SFT 权重。

```bash
python chat.py --model_path ./sft_checkpoints/best.pt
python chat.py --model_path ./sft_checkpoints/best.pt --lora_path ./lora_checkpoints/best.pt
python chat.py --model_path ./dpo_checkpoints/best.pt
```

输入 `/clear` 清空对话历史，输入 `/exit` 退出。

## 实际表现与不足

模型能续写中文段落，也能按要求分点回答或写出短诗，但回答的流畅度和正确性还有明显差距。

- **事实和推理不可靠。** 测试中，DPO 模型答错了中国首都，还给出了“1 + 1 = 1”的分步解释。
- **容易重复和串题。** 写诗时会反复生成同一句话，多轮对话中有时会把上一轮的内容带进新回答。
- **评估有限。** 目前只做了少量对话测试，尚未系统比较 SFT 和 DPO 的回答质量，也没有验证医疗 LoRA 在独立测试集上的效果。
