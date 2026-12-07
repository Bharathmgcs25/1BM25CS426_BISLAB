import math, random, itertools
print("Name: Bharath M G   USN: 1BM25CS426")

NAMES = list("ABCDEFGHIJ")
XY = [(2, 3), (8, 2), (5, 9), (9, 8), (5, 5), (1, 3), (3, 6), (7, 5), (6, 1), (9, 4)]
N = len(XY)
D = [[math.dist(a, b) for b in XY] for a in XY]

ANTS, ALPHA, BETA, RHO, Q, TAU0, ITERATIONS = 10, 1.0, 3.0, 0.5, 100.0, 1.0, 50
random.seed(3)

def tour_length(t):
    return sum(D[t[i]][t[(i + 1) % N]] for i in range(N))

def build_tour(tau):
    cur = random.randrange(N)
    tour, left = [cur], set(range(N)) - {cur}
    while left:
        cand = list(left)
        w = [(tau[cur][j] ** ALPHA) * ((1 / D[cur][j]) ** BETA) for j in cand]
        nxt = random.choices(cand, weights=w)[0]
        tour.append(nxt); left.remove(nxt); cur = nxt
    return tour

def aco():
    tau = [[TAU0] * N for _ in range(N)]
    best, best_len = None, float("inf")
    for it in range(1, ITERATIONS + 1):
        tours = [build_tour(tau) for _ in range(ANTS)]
        for t in tours:
            L = tour_length(t)
            if L < best_len:
                best, best_len = t[:], L
        for i in range(N):
            for j in range(N):
                tau[i][j] *= (1 - RHO)
        for t in tours:
            dep = Q / tour_length(t)
            for k in range(N):
                a, b = t[k], t[(k + 1) % N]
                tau[a][b] += dep; tau[b][a] += dep
        if it == 1 or it % 10 == 0:
            print(f"Iteration {it:2d} | Best tour length so far: {best_len:.3f} km")
    return best, best_len

def brute_force():
    best = min(itertools.permutations(range(1, N)), key=lambda p: tour_length((0,) + p))
    return (0,) + best, tour_length((0,) + best)

if __name__ == "__main__":
    t, L = aco()
    i = t.index(0); t = t[i:] + t[:i]
    print("\nBest route:", " -> ".join(NAMES[c] for c in t + [0]))
    print(f"Best length: {L:.3f} km")
    bt, bL = brute_force()
    print(f"Brute-force optimum (check): {bL:.3f} km")
