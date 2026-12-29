import torch
import torch.nn as nn

torch.manual_seed(0)
names = ["study", "sleep", "phone", "age", "noise"]
x = torch.randn(300, 5)
y = (2 * x[:, 0] + x[:, 1] - x[:, 2] > 0).float().unsqueeze(1)
model = nn.Linear(5, 1)
opt = torch.optim.Adam(model.parameters(), lr=0.05)
for _ in range(200):
    loss = nn.BCEWithLogitsLoss()(model(x), y)
    opt.zero_grad(); loss.backward(); opt.step()
weights = model.weight.data.squeeze(0).tolist()
for name, w in sorted(zip(names, weights), key=lambda p: -abs(p[1])):
    print(name, round(w, 2))
