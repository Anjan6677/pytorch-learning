import torch
import torch.nn as nn

torch.manual_seed(0)
# features: user interest, ad relevance, position
x = torch.rand(500, 3)
y = (x[:, 0] + x[:, 1] - x[:, 2] > 0.8).float().unsqueeze(1)
model = nn.Sequential(nn.Linear(3, 16), nn.ReLU(), nn.Linear(16, 1), nn.Sigmoid())
opt = torch.optim.Adam(model.parameters(), lr=0.01)
for _ in range(200):
    loss = nn.BCELoss()(model(x), y)
    opt.zero_grad(); loss.backward(); opt.step()
with torch.no_grad():
    print("predicted CTR for a good ad:", round(model(torch.tensor([[0.9, 0.9, 0.1]])).item(), 3))
    print("predicted CTR for a bad ad:", round(model(torch.tensor([[0.1, 0.1, 0.9]])).item(), 3))
