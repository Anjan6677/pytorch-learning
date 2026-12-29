import torch
import torch.nn as nn

torch.manual_seed(0)
x = torch.randn(1000, 4)
y = (torch.rand(1000) < 0.05).float().unsqueeze(1)
x[y.squeeze(1) == 1] += 1.5
model = nn.Sequential(nn.Linear(4, 16), nn.ReLU(), nn.Linear(16, 1))
opt = torch.optim.Adam(model.parameters(), lr=0.01)
loss_fn = nn.BCEWithLogitsLoss(pos_weight=torch.tensor([19.0]))
for _ in range(100):
    loss = loss_fn(model(x), y)
    opt.zero_grad(); loss.backward(); opt.step()
with torch.no_grad():
    pred = (torch.sigmoid(model(x)) > 0.5).float()
    tp = ((pred == 1) & (y == 1)).sum().item()
    print("fraud caught:", tp, "of", int(y.sum().item()))
