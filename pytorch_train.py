import torch
import torch.nn as nn

# data: y = 2x + 1
x = torch.tensor([[1.0], [2.0], [3.0], [4.0], [5.0]])
y = torch.tensor([[3.0], [5.0], [7.0], [9.0], [11.0]])

model = nn.Linear(1, 1)
optimizer = torch.optim.SGD(model.parameters(), lr=0.01)
loss_fn = nn.MSELoss()

for epoch in range(200):
    pred = model(x)
    loss = loss_fn(pred, y)
    optimizer.zero_grad()
    loss.backward()
    optimizer.step()
    if epoch % 50 == 0:
        print("epoch", epoch, "loss", round(loss.item(), 4))

print("weight:", round(model.weight.item(), 2), "bias:", round(model.bias.item(), 2))
print("predict x=10:", round(model(torch.tensor([[10.0]])).item(), 2))
