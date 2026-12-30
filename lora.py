import math
import torch
import torch.nn as nn

class LoRALinear(nn.Module):
    def __init__(self, linear, r=8, alpha=16, dropout=0.05):
        super().__init__()
        self.linear = linear
        self.r = r
        self.alpha = alpha
        self.scaling = alpha / r
        for param in self.linear.parameters():
            param.requires_grad = False
        in_features = linear.in_features
        out_features = linear.out_features
        self.lora_A = nn.Linear(in_features, r, bias=False)
        self.lora_B = nn.Linear(r, out_features, bias=False)
        self.dropout = nn.Dropout(dropout)
        nn.init.kaiming_uniform_(self.lora_A.weight, a=math.sqrt(5))
        nn.init.zeros_(self.lora_B.weight)

    def forward(self, x):
        base_output = self.linear(x)
        lora_output = self.lora_B(self.lora_A(self.dropout(x)))
        return base_output + self.scaling * lora_output
    
def inject_lora(model, r=8, alpha=16, dropout=0.05):
    for param in model.parameters():
        param.requires_grad = False
    for block in model.blocks:
        linear = block.attn.qkv
        block.attn.qkv = LoRALinear(linear, r=r, alpha=alpha, dropout=dropout).to(linear.weight)
    return model

def save_lora(model, save_path):
    lora_state_dict = {}
    for name, param in model.named_parameters():
        if "lora_A" in name or "lora_B" in name:
            lora_state_dict[name] = param.detach().cpu()
    layer = model.blocks[0].attn.qkv
    torch.save({
        "lora_state_dict": lora_state_dict,
        "r": layer.r,
        "alpha": layer.alpha,
        "dropout": layer.dropout.p
    }, save_path)

def load_lora(model, lora_path):
    checkpoint = torch.load(lora_path, map_location="cpu", weights_only=True)
    model = inject_lora(model, r=checkpoint["r"], alpha=checkpoint["alpha"], dropout=checkpoint["dropout"])
    model.load_state_dict(checkpoint["lora_state_dict"], strict=False)
    return model

@torch.no_grad()
def merge_lora(model):
    for block in model.blocks:
        layer = block.attn.qkv
        if isinstance(layer, LoRALinear):
            delta_w = (layer.lora_B.weight @ layer.lora_A.weight) * layer.scaling
            layer.linear.weight.add_(delta_w)
            block.attn.qkv = layer.linear
    return model


