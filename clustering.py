import torch

torch.manual_seed(0)
centers = torch.tensor([[0., 0.], [5., 5.], [0., 5.]])
x = torch.cat([c + torch.randn(30, 2) * 0.5 for c in centers])
centroids = x[torch.randperm(len(x))[:3]].clone()
for _ in range(20):
    labels = torch.cdist(x, centroids).argmin(dim=1)
    for k in range(3):
        centroids[k] = x[labels == k].mean(dim=0)
print("centroids:", [[round(v, 2) for v in c] for c in centroids.tolist()])
print("cluster sizes:", [(labels == k).sum().item() for k in range(3)])
