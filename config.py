from dataclasses import dataclass

@dataclass
class GPTConfig:
    vocab_size: int = 12000
    block_size: int = 768
    n_layer: int = 6
    n_head: int = 8
    n_embd: int = 512
    dropout: float = 0.1
    bias: bool = True

