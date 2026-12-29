import torch
import torch.nn as nn

class LoRALinear(nn.Module):
    def __init__(self, in_f, out_f, r=2):
        super().__init__()
        self.base = nn.Linear(in_f, out_f)
        self.base.weight.requires_grad = False
        self.base.bias.requires_grad = False
        self.A = nn.Parameter(torch.randn(r, in_f) * 0.01)
        self.B = nn.Parameter(torch.zeros(out_f, r))
    def forward(self, x):
        return self.base(x) + x @ self.A.T @ self.B.T

model = LoRALinear(16, 8, r=2)
trainable = sum(p.numel() for p in model.parameters() if p.requires_grad)
total = sum(p.numel() for p in model.parameters())
print("trainable:", trainable, "total:", total)
print("output shape:", tuple(model(torch.randn(3, 16)).shape))
