import torch
import torch.nn as nn

def train(use_reg):
    torch.manual_seed(0)
    x = torch.randn(200, 10); y = (x[:, 0] > 0).float().unsqueeze(1)
    layers = [nn.Linear(10, 32), nn.ReLU()]
    if use_reg:
        layers.append(nn.Dropout(0.5))
    layers += [nn.Linear(32, 1), nn.Sigmoid()]
    model = nn.Sequential(*layers)
    opt = torch.optim.Adam(model.parameters(), lr=0.01, weight_decay=0.01 if use_reg else 0)
    for _ in range(100):
        loss = nn.BCELoss()(model(x), y)
        opt.zero_grad(); loss.backward(); opt.step()
    model.eval()
    with torch.no_grad():
        return ((model(x) > 0.5).float() == y).float().mean().item()

print("no regularization:", round(train(False), 3))
print("dropout + weight decay:", round(train(True), 3))
