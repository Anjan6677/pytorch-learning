import torch
from torch.utils.data import TensorDataset, DataLoader

x = torch.randn(100, 2)
y = (x[:, 0] + x[:, 1] > 0).float().unsqueeze(1)

dataset = TensorDataset(x, y)
loader = DataLoader(dataset, batch_size=16, shuffle=True)

print("total samples:", len(dataset))
print("batches:", len(loader))
for i, (batch_x, batch_y) in enumerate(loader):
    print("batch", i + 1, "x shape", tuple(batch_x.shape), "y shape", tuple(batch_y.shape))
    if i == 2:
        break
