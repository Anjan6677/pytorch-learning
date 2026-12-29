import torch
import torch.nn as nn
import io

model = nn.Sequential(nn.Linear(64, 64), nn.ReLU(), nn.Linear(64, 10))
quantized = torch.quantization.quantize_dynamic(model, {nn.Linear}, dtype=torch.qint8)

def size_kb(m):
    buf = io.BytesIO()
    torch.save(m.state_dict(), buf)
    return round(len(buf.getvalue()) / 1024, 1)

print("float32 KB:", size_kb(model))
print("int8 KB:", size_kb(quantized))
print("output shape:", tuple(quantized(torch.randn(2, 64)).shape))
