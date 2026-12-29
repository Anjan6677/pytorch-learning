import torch
import torch.nn as nn

torch.manual_seed(0)
x = torch.randn(200, 10) * 0.5
encoder = nn.Sequential(nn.Linear(10, 3))
decoder = nn.Sequential(nn.Linear(3, 10))
opt = torch.optim.Adam(list(encoder.parameters()) + list(decoder.parameters()), lr=0.01)
for _ in range(200):
    loss = nn.MSELoss()(decoder(encoder(x)), x)
    opt.zero_grad(); loss.backward(); opt.step()
with torch.no_grad():
    normal_error = ((decoder(encoder(x)) - x) ** 2).mean().item()
    anomaly = torch.ones(1, 10) * 3
    anomaly_error = ((decoder(encoder(anomaly)) - anomaly) ** 2).mean().item()
print("normal error:", round(normal_error, 3))
print("anomaly error:", round(anomaly_error, 3))
