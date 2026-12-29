import torch
import torch.nn as nn
import torch.nn.functional as F

image_encoder = nn.Sequential(nn.Flatten(), nn.Linear(3 * 8 * 8, 16))
text_encoder = nn.Embedding(100, 16)
image_emb = F.normalize(image_encoder(torch.randn(4, 3, 8, 8)), dim=1)
text_emb = F.normalize(text_encoder(torch.tensor([5, 12, 30, 7])), dim=1)
similarity = image_emb @ text_emb.T
print("similarity matrix shape:", tuple(similarity.shape))
print("best text match per image:", similarity.argmax(dim=1).tolist())
