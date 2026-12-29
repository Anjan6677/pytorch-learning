import torch

torch.manual_seed(0)
x = torch.linspace(0, 3, 50).unsqueeze(1)
y = torch.sin(x) + torch.randn(50, 1) * 0.05
pred = torch.zeros_like(y)
for stage in range(5):
    residual = y - pred
    # weak learner: fit residual with a small linear model
    w = torch.linalg.lstsq(torch.cat([x, torch.ones_like(x)], 1), residual).solution
    pred = pred + 0.5 * (torch.cat([x, torch.ones_like(x)], 1) @ w)
    print("stage", stage, "loss", round(((y - pred) ** 2).mean().item(), 4))
