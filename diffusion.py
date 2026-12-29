import torch

torch.manual_seed(0)
x = torch.randn(1, 8)
print("clean mean:", round(x.mean().item(), 3))
noisy = x.clone()
for step in range(5):
    noisy = noisy + torch.randn_like(noisy) * 0.3
    print("noise step", step, "std", round(noisy.std().item(), 3))
denoised = noisy.clone()
for step in range(5):
    denoised = denoised * 0.8
    print("denoise step", step, "std", round(denoised.std().item(), 3))
