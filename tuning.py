import torch
import torch.nn as nn

def train(lr):
    torch.manual_seed(0)
    x = torch.randn(200, 2); y = (x[:, 0] + x[:, 1] > 0).float().unsqueeze(1)
    model = nn.Sequential(nn.Linear(2, 16), nn.ReLU(), nn.Linear(16, 1), nn.Sigmoid())
    opt = torch.optim.Adam(model.parameters(), lr=lr)
    for _ in range(100):
        loss = nn.BCELoss()(model(x), y)
        opt.zero_grad(); loss.backward(); opt.step()
    return round(loss.item(), 4)

for lr in [0.001, 0.01, 0.1]:
    print("lr", lr, "final loss", train(lr))
