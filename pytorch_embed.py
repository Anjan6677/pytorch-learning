import torch
import torch.nn as nn

words = ["anjan", "loves", "ai", "agents", "python", "job"]
word_to_id = {w: i for i, w in enumerate(words)}

embedding = nn.Embedding(num_embeddings=len(words), embedding_dim=4)
ids = torch.tensor([word_to_id["anjan"], word_to_id["ai"], word_to_id["python"]])
vectors = embedding(ids)

print("words:", ["anjan", "ai", "python"])
print("vectors shape:", tuple(vectors.shape))
print(vectors)

a = embedding(torch.tensor([word_to_id["ai"]]))[0]
b = embedding(torch.tensor([word_to_id["agents"]]))[0]
sim = torch.nn.functional.cosine_similarity(a, b, dim=0)
print("ai vs agents similarity:", round(sim.item(), 3))
