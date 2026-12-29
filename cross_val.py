import torch

torch.manual_seed(0)
x = torch.randn(100, 2)
y = (x[:, 0] + x[:, 1] > 0).float()
scores = []
for fold in range(5):
    test = torch.arange(fold * 20, fold * 20 + 20)
    mask = torch.ones(100, dtype=torch.bool); mask[test] = False
    w = torch.linalg.lstsq(x[mask], y[mask].unsqueeze(1)).solution
    pred = (x[test] @ w).squeeze(1) > 0.5
    acc = (pred == (y[test] > 0.5)).float().mean().item()
    scores.append(acc)
    print("fold", fold, "accuracy", round(acc, 2))
print("mean accuracy:", round(sum(scores) / 5, 3))
