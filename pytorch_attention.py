import torch
import torch.nn.functional as F

x = torch.tensor([[1.0, 0.0, 1.0, 0.0],
                  [0.0, 1.0, 0.0, 1.0],
                  [1.0, 1.0, 0.0, 0.0]])
words = ["anjan", "loves", "ai"]

Q = K = V = x
scores = Q @ K.T / (4 ** 0.5)
weights = F.softmax(scores, dim=-1)
output = weights @ V

print("attention weights:")
for i, w in enumerate(words):
    print(w, [round(v, 2) for v in weights[i].tolist()])
print("output shape:", tuple(output.shape))
