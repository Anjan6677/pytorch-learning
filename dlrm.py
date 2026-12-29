import torch
import torch.nn as nn

class DLRM(nn.Module):
    def __init__(self):
        super().__init__()
        self.user_emb = nn.Embedding(100, 8)
        self.item_emb = nn.Embedding(100, 8)
        self.mlp = nn.Sequential(nn.Linear(8 + 8 + 3, 16), nn.ReLU(), nn.Linear(16, 1), nn.Sigmoid())
    def forward(self, user, item, dense):
        x = torch.cat([self.user_emb(user), self.item_emb(item), dense], dim=1)
        return self.mlp(x)

model = DLRM()
prob = model(torch.tensor([1, 2]), torch.tensor([5, 9]), torch.randn(2, 3))
print("click probabilities:", [round(v, 3) for v in prob.squeeze(1).tolist()])
