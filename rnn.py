import torch
import torch.nn as nn

seq = torch.tensor([[[1.0], [2.0], [3.0], [4.0]]])
target = torch.tensor([[5.0]])
rnn = nn.RNN(1, 8, batch_first=True)
head = nn.Linear(8, 1)
opt = torch.optim.Adam(list(rnn.parameters()) + list(head.parameters()), lr=0.01)
for _ in range(200):
    out, _ = rnn(seq)
    loss = nn.MSELoss()(head(out[:, -1]), target)
    opt.zero_grad(); loss.backward(); opt.step()
print("next number prediction:", round(head(rnn(seq)[0][:, -1]).item(), 2))
