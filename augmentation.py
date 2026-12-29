import torch

torch.manual_seed(0)
image = torch.rand(1, 4, 4)
flipped = torch.flip(image, dims=[2])
rotated = torch.rot90(image, k=1, dims=[1, 2])
noisy = image + torch.randn_like(image) * 0.1
print("original mean:", round(image.mean().item(), 3))
print("flipped shape:", tuple(flipped.shape))
print("rotated shape:", tuple(rotated.shape))
print("noisy mean:", round(noisy.mean().item(), 3))
