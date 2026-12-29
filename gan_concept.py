import torch
import torch.nn as nn

generator = nn.Sequential(nn.Linear(8, 32), nn.ReLU(), nn.Linear(32, 16), nn.Tanh())
discriminator = nn.Sequential(nn.Linear(16, 32), nn.ReLU(), nn.Linear(32, 1), nn.Sigmoid())
real = torch.randn(32, 16)
fake = generator(torch.randn(32, 8))
loss_fn = nn.BCELoss()
d_loss = loss_fn(discriminator(real), torch.ones(32, 1)) + loss_fn(discriminator(fake.detach()), torch.zeros(32, 1))
g_loss = loss_fn(discriminator(fake), torch.ones(32, 1))
print("discriminator loss:", round(d_loss.item(), 3))
print("generator loss:", round(g_loss.item(), 3))
print("fake shape:", tuple(fake.shape))
