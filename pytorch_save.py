import torch
import torch.nn as nn

x = torch.tensor([[8.,7.],[7.,6.],[9.,8.],[2.,5.],[1.,4.],[3.,6.],
                  [6.,7.],[0.,3.],[10.,8.],[2.,4.]])
y = torch.tensor([[1.],[1.],[1.],[0.],[0.],[0.],[1.],[0.],[1.],[0.]])

model = nn.Sequential(nn.Linear(2, 8), nn.ReLU(), nn.Linear(8, 1), nn.Sigmoid())
optimizer = torch.optim.Adam(model.parameters(), lr=0.05)
loss_fn = nn.BCELoss()
for epoch in range(300):
    loss = loss_fn(model(x), y)
    optimizer.zero_grad(); loss.backward(); optimizer.step()

torch.save(model.state_dict(), "pass_model.pt")
print("model saved")

loaded = nn.Sequential(nn.Linear(2, 8), nn.ReLU(), nn.Linear(8, 1), nn.Sigmoid())
loaded.load_state_dict(torch.load("pass_model.pt"))
loaded.eval()
p = loaded(torch.tensor([[8.0, 7.0]])).item()
print(f"loaded model: study 8h sleep 7h -> pass chance {p:.0%}")
