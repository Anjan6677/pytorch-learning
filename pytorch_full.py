import torch
import torch.nn as nn
from torch.utils.data import TensorDataset, DataLoader

torch.manual_seed(42)
x = torch.randn(500, 2)
y = (x[:, 0] + x[:, 1] > 0).float().unsqueeze(1)

loader = DataLoader(TensorDataset(x, y), batch_size=32, shuffle=True)
model = nn.Sequential(nn.Linear(2, 16), nn.ReLU(), nn.Linear(16, 1), nn.Sigmoid())
optimizer = torch.optim.Adam(model.parameters(), lr=0.01)
loss_fn = nn.BCELoss()

for epoch in range(20):
    total = 0
    for batch_x, batch_y in loader:
        loss = loss_fn(model(batch_x), batch_y)
        optimizer.zero_grad(); loss.backward(); optimizer.step()
        total += loss.item()
    if epoch % 5 == 0:
        print("epoch", epoch, "loss", round(total / len(loader), 4))

with torch.no_grad():
    pred = (model(x) > 0.5).float()
    acc = (pred == y).float().mean().item()
print(f"accuracy: {acc:.0%}")
