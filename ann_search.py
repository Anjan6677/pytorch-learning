import torch
import torch.nn.functional as F
import time

torch.manual_seed(0)
items = F.normalize(torch.randn(100000, 32), dim=1)
query = F.normalize(torch.randn(1, 32), dim=1)
start = time.time()
scores = (items @ query.T).squeeze(1)
top = torch.topk(scores, 5)
print("searched 100k items in", round(time.time() - start, 3), "seconds")
print("top 5:", top.indices.tolist())
