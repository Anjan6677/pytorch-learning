import torch
import torch.nn as nn

class Block(nn.Module):
    def __init__(self, dim=16):
        super().__init__()
        self.attn = nn.MultiheadAttention(dim, num_heads=4, batch_first=True)
        self.ff = nn.Sequential(nn.Linear(dim, 64), nn.ReLU(), nn.Linear(64, dim))
        self.norm1 = nn.LayerNorm(dim)
        self.norm2 = nn.LayerNorm(dim)
    def forward(self, x):
        a, _ = self.attn(x, x, x)
        x = self.norm1(x + a)
        x = self.norm2(x + self.ff(x))
        return x

embedding = nn.Embedding(100, 16)
block = Block()
ids = torch.tensor([[5, 12, 30, 7, 42]])
x = embedding(ids)
out = block(x)
print("input shape:", tuple(x.shape))
print("output shape:", tuple(out.shape))
print("params:", sum(p.numel() for p in block.parameters()))
