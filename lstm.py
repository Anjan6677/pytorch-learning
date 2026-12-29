import torch
import torch.nn as nn

seq = torch.tensor([[[1.0], [0.0], [0.0], [0.0], [0.0]]])
target = torch.tensor([[1.0]])
lstm = nn.LSTM(1, 8, batch_first=True)
head = nn.Linear(8, 1)
opt = torch.optim.Adam(list(lstm.parameters()) + list(head.parameters()), lr=0.01)
for _ in range(200):
    out, _ = lstm(seq)
    loss = nn.MSELoss()(head(out[:, -1]), target)
    opt.zero_grad(); loss.backward(); opt.step()
print("remembered first value:", round(head(lstm(seq)[0][:, -1]).item(), 2))
