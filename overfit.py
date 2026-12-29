import torch
import torch.nn as nn

torch.manual_seed(0)
x = torch.randn(40, 20)
y = (x[:, 0] > 0).float().unsqueeze(1)
x_test = torch.randn(200, 20)
y_test = (x_test[:, 0] > 0).float().unsqueeze(1)
model = nn.Sequential(nn.Linear(20, 64), nn.ReLU(), nn.Linear(64, 1), nn.Sigmoid())
opt = torch.optim.Adam(model.parameters(), lr=0.01)
for _ in range(300):
    loss = nn.BCELoss()(model(x), y)
    opt.zero_grad(); loss.backward(); opt.step()
with torch.no_grad():
    train_acc = ((model(x) > 0.5).float() == y).float().mean().item()
    test_acc = ((model(x_test) > 0.5).float() == y_test).float().mean().item()
print("train accuracy:", round(train_acc, 2))
print("test accuracy:", round(test_acc, 2))
