import torch

# 4 nodes in a line: 0-1-2-3, average neighbor features
features = torch.tensor([[1.0, 0.0], [0.0, 1.0], [1.0, 1.0], [0.0, 0.0]])
adj = torch.tensor([[1., 1, 0, 0], [1, 1, 1, 0], [0, 1, 1, 1], [0, 0, 1, 1]])
adj = adj / adj.sum(dim=1, keepdim=True)
updated = adj @ features
print("original:", features.tolist())
print("after neighbor averaging:", [[round(v, 2) for v in r] for r in updated.tolist()])
