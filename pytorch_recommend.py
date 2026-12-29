import torch
import torch.nn as nn

# 5 users, 6 items, ratings 1-5 (user_id, item_id, rating)
data = [(0,0,5),(0,1,4),(0,2,1),(1,0,4),(1,3,5),(1,4,2),
        (2,1,5),(2,2,4),(2,5,1),(3,3,4),(3,4,5),(3,0,2),
        (4,5,5),(4,2,4),(4,1,1)]
users = torch.tensor([d[0] for d in data])
items = torch.tensor([d[1] for d in data])
ratings = torch.tensor([float(d[2]) for d in data])

class Recommender(nn.Module):
    def __init__(self):
        super().__init__()
        self.user_emb = nn.Embedding(5, 8)
        self.item_emb = nn.Embedding(6, 8)
    def forward(self, u, i):
        return (self.user_emb(u) * self.item_emb(i)).sum(1)

model = Recommender()
optimizer = torch.optim.Adam(model.parameters(), lr=0.05)
loss_fn = nn.MSELoss()
for epoch in range(300):
    loss = loss_fn(model(users, items), ratings)
    optimizer.zero_grad(); loss.backward(); optimizer.step()

print("loss:", round(loss.item(), 3))
with torch.no_grad():
    for item in range(6):
        p = model(torch.tensor([0]), torch.tensor([item])).item()
        print(f"user 0, item {item}: predicted rating {p:.1f}")
