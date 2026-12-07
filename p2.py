import numpy as np
print("Name: Bharath M G   USN: 1BM25CS426")

SHOPS = np.array([(2, 3), (8, 2), (5, 9), (9, 8)], dtype=float)

def total_distance(pos):
    return float(np.sum(np.sqrt(np.sum((SHOPS - pos) ** 2, axis=1))))

NUM_PARTICLES = 20
ITERATIONS = 50
DIM = 2
LB, UB = 0.0, 10.0
V_MAX = 6.0
W_MAX, W_MIN = 0.9, 0.2
C1, C2 = 2.0, 2.0
np.random.seed(7)

def pso():
    pos = np.random.uniform(LB, UB, (NUM_PARTICLES, DIM))
    vel = np.zeros((NUM_PARTICLES, DIM))
    p_best = pos.copy()
    p_best_score = np.full(NUM_PARTICLES, np.inf)
    g_best, g_best_score = np.zeros(DIM), np.inf
    for it in range(ITERATIONS):
        w = W_MAX - it * ((W_MAX - W_MIN) / ITERATIONS)
        for i in range(NUM_PARTICLES):
            pos[i] = np.clip(pos[i], LB, UB)
            fit = total_distance(pos[i])
            if fit < p_best_score[i]:
                p_best_score[i], p_best[i] = fit, pos[i].copy()
            if fit < g_best_score:
                g_best_score, g_best = fit, pos[i].copy()
        r1 = np.random.random((NUM_PARTICLES, DIM))
        r2 = np.random.random((NUM_PARTICLES, DIM))
        vel = w * vel + C1 * r1 * (p_best - pos) + C2 * r2 * (g_best - pos)
        vel = np.clip(vel, -V_MAX, V_MAX)
        pos = pos + vel
        if (it + 1) % 10 == 0:
            print(f"Iteration {it + 1:2d} | Best total distance so far: {g_best_score:.4f} km")
    return g_best, g_best_score

if __name__ == "__main__":
    best, dist = pso()
    print(f"\nBest warehouse location: x = {best[0]:.3f} km, y = {best[1]:.3f} km")
    print(f"Total distance to all shops: {dist:.4f} km")
    for name, shop in zip("ABCD", SHOPS):
        print(f"  Distance to shop {name}: {np.linalg.norm(best - shop):.3f} km")
