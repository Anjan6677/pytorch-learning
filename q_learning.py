import random

random.seed(0)
# 3x3 grid, goal at state 8, actions: up, down, left, right
Q = [[0.0] * 4 for _ in range(9)]
moves = [-3, 3, -1, 1]
for episode in range(500):
    state = 0
    for _ in range(20):
        action = random.randrange(4) if random.random() < 0.2 else max(range(4), key=lambda a: Q[state][a])
        nxt = state + moves[action]
        if nxt < 0 or nxt > 8 or (action == 2 and state % 3 == 0) or (action == 3 and state % 3 == 2):
            nxt = state
        reward = 10.0 if nxt == 8 else -0.1
        Q[state][action] += 0.1 * (reward + 0.9 * max(Q[nxt]) - Q[state][action])
        state = nxt
        if state == 8:
            break
state, path = 0, [0]
for _ in range(10):
    state = state + moves[max(range(4), key=lambda a: Q[state][a])]
    path.append(state)
    if state == 8:
        break
print("learned path:", path)
