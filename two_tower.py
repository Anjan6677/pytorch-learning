import torch
import torch.nn as nn
import torch.nn.functional as F

torch.manual_seed(0)
user_tower = nn.Sequential(nn.Linear(8, 16), nn.ReLU(), nn.Linear(16, 8))
item_tower = nn.Sequential(nn.Linear(8, 16), nn.ReLU(), nn.Linear(16, 8))
user = F.normalize(user_tower(torch.randn(1, 8)), dim=1)
items = F.normalize(item_tower(torch.randn(100, 8)), dim=1)
scores = (items @ user.T).squeeze(1)
top = torch.topk(scores, 5)
print("top 5 items:", top.indices.tolist())
print("scores:", [round(v, 3) for v in top.values.tolist()])
