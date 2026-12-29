import torch
import torch.nn as nn

words = ["anjan", "loves", "ai", "python", "agents", "job"]
wid = {w: i for i, w in enumerate(words)}
sentences = [["anjan","loves","ai"],["anjan","loves","python"],
             ["ai","agents","job"],["python","agents","job"]]

class NextWord(nn.Module):
    def __init__(self):
        super().__init__()
        self.emb = nn.Embedding(len(words), 16)
        self.block = nn.TransformerEncoderLayer(16, 4, 64, batch_first=True)
        self.head = nn.Linear(16, len(words))
    def forward(self, x):
        h = self.block(self.emb(x))
        return self.head(h[:, -1])

model = NextWord()
opt = torch.optim.Adam(model.parameters(), lr=0.01)
loss_fn = nn.CrossEntropyLoss()
for epoch in range(200):
    total = 0
    for s in sentences:
        x = torch.tensor([[wid[s[0]], wid[s[1]]]])
        y = torch.tensor([wid[s[2]]])
        loss = loss_fn(model(x), y)
        opt.zero_grad(); loss.backward(); opt.step()
        total += loss.item()

for pair in [["anjan","loves"],["ai","agents"]]:
    x = torch.tensor([[wid[pair[0]], wid[pair[1]]]])
    pred = words[model(x).argmax().item()]
    print(pair, "->", pred)
