import torch
import torch.nn as nn

backbone = nn.Sequential(nn.Linear(20, 32), nn.ReLU(), nn.Linear(32, 16), nn.ReLU())
for p in backbone.parameters():
    p.requires_grad = False
head = nn.Linear(16, 2)
model = nn.Sequential(backbone, head)
x = torch.randn(50, 20)
y = torch.randint(0, 2, (50,))
opt = torch.optim.Adam(head.parameters(), lr=0.01)
for _ in range(100):
    loss = nn.CrossEntropyLoss()(model(x), y)
    opt.zero_grad(); loss.backward(); opt.step()
print("loss:", round(loss.item(), 3))
print("trainable params:", sum(p.numel() for p in model.parameters() if p.requires_grad))
