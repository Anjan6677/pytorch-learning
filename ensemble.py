import torch
import torch.nn as nn

torch.manual_seed(0)
x = torch.randn(200, 2)
y = (x[:, 0] + x[:, 1] > 0).float().unsqueeze(1)
preds = []
for seed in range(5):
    torch.manual_seed(seed)
    model = nn.Sequential(nn.Linear(2, 8), nn.ReLU(), nn.Linear(8, 1), nn.Sigmoid())
    opt = torch.optim.Adam(model.parameters(), lr=0.01)
    for _ in range(100):
        loss = nn.BCELoss()(model(x), y)
        opt.zero_grad(); loss.backward(); opt.step()
    with torch.no_grad():
        preds.append(model(x))
avg = torch.stack(preds).mean(dim=0)
acc = ((avg > 0.5).float() == y).float().mean().item()
print("ensemble accuracy:", round(acc, 3))
