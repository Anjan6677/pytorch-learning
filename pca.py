import torch

torch.manual_seed(0)
x = torch.randn(100, 10)
x = x - x.mean(dim=0)
u, s, v = torch.pca_lowrank(x, q=2)
reduced = x @ v
print("original:", tuple(x.shape))
print("reduced:", tuple(reduced.shape))
print("first rows:", [[round(n, 2) for n in r] for r in reduced[:3].tolist()])
