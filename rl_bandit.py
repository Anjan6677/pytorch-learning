import random

random.seed(0)
true_probs = [0.2, 0.5, 0.8]
counts = [0, 0, 0]
rewards = [0.0, 0.0, 0.0]
epsilon = 0.1
for step in range(500):
    if random.random() < epsilon or 0 in counts:
        arm = random.randrange(3)
    else:
        arm = max(range(3), key=lambda i: rewards[i] / counts[i])
    reward = 1.0 if random.random() < true_probs[arm] else 0.0
    counts[arm] += 1
    rewards[arm] += reward
print("counts:", counts)
print("estimated probs:", [round(rewards[i] / counts[i], 2) for i in range(3)])
