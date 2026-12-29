import torch
import torch.nn as nn

torch.manual_seed(42)
x = torch.randn(200, 1, 8, 8) * 0.1
y = torch.randint(0, 2, (200,))
for i in range(200):
    if y[i] == 1:
        x[i, 0, 3:5, 3:5] += 2.0

model = nn.Sequential(
    nn.Conv2d(1, 8, 3, padding=1), nn.ReLU(),
    nn.MaxPool2d(2),
    nn.Flatten(),
    nn.Linear(8 * 4 * 4, 2),
)
opt = torch.optim.Adam(model.parameters(), lr=0.01)
loss_fn = nn.CrossEntropyLoss()
for epoch in range(30):
    loss = loss_fn(model(x), y)
    opt.zero_grad(); loss.backward(); opt.step()

with torch.no_grad():
    acc = (model(x).argmax(1) == y).float().mean().item()
print(f"accuracy: {acc:.0%}")
