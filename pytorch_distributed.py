import torch

# Simulate 4 workers each computing a gradient, then average (all-reduce)
torch.manual_seed(0)
workers = [torch.randn(5) for _ in range(4)]
for i, g in enumerate(workers):
    print("worker", i, [round(v, 2) for v in g.tolist()])
average = torch.stack(workers).mean(dim=0)
print("averaged gradient:", [round(v, 2) for v in average.tolist()])
