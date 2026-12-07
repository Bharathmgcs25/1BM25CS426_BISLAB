import math, random, numpy as np
print("Name: Bharath M G   USN: 1BM25CS426")

ANCHORS = [(0, 0), (10, 0), (5, 10)]
TRUE_POS = (4, 6)
MEASURED = [math.dist(TRUE_POS, a) for a in ANCHORS]      # 7.211, 8.485, 4.123 km

def fitness(p):
    return sum((math.dist(p, a) - d) ** 2 for a, d in zip(ANCHORS, MEASURED))

WOLVES, ITERATIONS, DIM = 20, 50, 2
LB, UB = 0.0, 10.0
random.seed(5); np.random.seed(5)

def gwo():
    X = np.random.uniform(LB, UB, (WOLVES, DIM))
    alpha = (np.zeros(DIM), float("inf"))
    beta = (np.zeros(DIM), float("inf"))
    delta = (np.zeros(DIM), float("inf"))
    for t in range(ITERATIONS):
        for i in range(WOLVES):
            X[i] = np.clip(X[i], LB, UB)
            f = fitness(X[i])
            if f < alpha[1]:
                delta, beta, alpha = beta, alpha, (X[i].copy(), f)
            elif f < beta[1]:
                delta, beta = beta, (X[i].copy(), f)
            elif f < delta[1]:
                delta = (X[i].copy(), f)
        a = 2 - t * (2 / ITERATIONS)
        for i in range(WOLVES):
            for j in range(DIM):
                est = []
                for leader in (alpha, beta, delta):
                    A = 2 * a * random.random() - a
                    C = 2 * random.random()
                    est.append(leader[0][j] - A * abs(C * leader[0][j] - X[i, j]))
                X[i, j] = sum(est) / 3
        if (t + 1) % 10 == 0:
            print(f"Iteration {t + 1:2d} | Best fitness so far: {alpha[1]:.6f}")
    return alpha

if __name__ == "__main__":
    pos, f = gwo()
    print(f"\nMeasured distances: {', '.join(f'{d:.3f}' for d in MEASURED)} km")
    print(f"Estimated sensor position: x = {pos[0]:.3f} km, y = {pos[1]:.3f} km")
    print(f"True sensor position     : x = {TRUE_POS[0]} km, y = {TRUE_POS[1]} km")
    print(f"Final fitness            : {f:.8f}")
    print(f"Position error           : {math.dist(pos, TRUE_POS) * 1000:.1f} meters")
