import math, numpy as np
print("Name: Bharath M G   USN: 1BM25CS426")

VOLUME = 8.0
N_NESTS, PA, ITERATIONS, ALPHA_STEP = 15, 0.25, 100, 0.1
LB, UB, DIM = 0.5, 6.0, 2
np.random.seed(11)

def area(nest):
    x, y = nest
    h = VOLUME / (x * y)
    return x * y + 2 * h * (x + y)

def levy(beta=1.5):
    num = math.gamma(1 + beta) * math.sin(math.pi * beta / 2)
    den = math.gamma((1 + beta) / 2) * beta * 2 ** ((beta - 1) / 2)
    sigma = (num / den) ** (1 / beta)
    u = np.random.randn(DIM) * sigma
    v = np.random.randn(DIM)
    return u / np.abs(v) ** (1 / beta)

def cuckoo_search():
    nests = np.random.uniform(LB, UB, (N_NESTS, DIM))
    fit = np.array([area(n) for n in nests])
    best = nests[fit.argmin()].copy()
    for it in range(1, ITERATIONS + 1):
        for i in range(N_NESTS):
            new = np.clip(nests[i] + ALPHA_STEP * levy() * (nests[i] - best), LB, UB)
            j = np.random.randint(N_NESTS)
            f = area(new)
            if f < fit[j]:
                nests[j], fit[j] = new, f
        worst = np.argsort(-fit)[: max(1, int(PA * N_NESTS))]
        for k in worst:
            nests[k] = np.random.uniform(LB, UB, DIM)
            fit[k] = area(nests[k])
        best = nests[fit.argmin()].copy()
        if it % 10 == 0:
            print(f"Iteration {it:3d} | Best area so far: {fit.min():.6f} m^2")
    return best, fit.min()

if __name__ == "__main__":
    b, a = cuckoo_search()
    print(f"\nBest length x : {b[0]:.4f} m")
    print(f"Best width y  : {b[1]:.4f} m")
    print(f"Height h      : {VOLUME / (b[0] * b[1]):.4f} m")
    print(f"Minimum area  : {a:.4f} m^2")
