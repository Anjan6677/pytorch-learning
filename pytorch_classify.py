import torch
import torch.nn as nn

# study hours, sleep hours -> pass(1) / fail(0)
x = torch.tensor([[8.,7.],[7.,6.],[9.,8.],[2.,5.],[1.,4.],[3.,6.],
                  [6.,7.],[0.,3.],[10.,8.],[2.,4.]])
y = torch.tensor([[1.],[1.],[1.],[0.],[0.],[0.],[1.],[0.],[1.],[0.]])

model = nn.Sequential(nn.Linear(2, 8), nn.ReLU(), nn.Linear(8, 1), nn.Sigmoid())
optimizer = torch.optim.Adam(model.parameters(), lr=0.05)
loss_fn = nn.BCELoss()

for epoch in range(300):
    pred = model(x)
    loss = loss_fn(pred, y)
    optimizer.zero_grad()
    loss.backward()
    optimizer.step()

print("loss:", round(loss.item(), 4))
for hours, sleep in [(8, 7), (1, 4), (5, 6)]:
    p = model(torch.tensor([[float(hours), float(sleep)]])).item()
    print(f"study {hours}h sleep {sleep}h -> pass chance {p:.0%}")
