import numpy as np
print("Name: Bharath M G   USN: 1BM25CS426")

# Research values: Sefiane & Benbouziane (2012), five-stock example
MU = np.array([0.116, 0.226, 0.252, 0.204, 0.110])
COV = np.array([
    [ 0.21728, -0.003376, -0.053492, -0.009264,  0.01064],
    [-0.003376, 0.00253,   0.008468,  0.002376, -0.00456],
    [-0.053492, 0.008468,  0.22247,  -0.031128, -0.02392],
    [-0.009264, 0.002376, -0.031128,  0.04068,   0.00276],
    [ 0.01064, -0.00456,  -0.02392,   0.00276,   0.01675]])
RF = 0.0
N_ASSETS = 5
POP_SIZE = 50
GENERATIONS = 100
CROSSOVER_RATE = 0.8
MUTATION_RATE = 0.1
ELITES = 2
rng = np.random.default_rng(1)

def repair(w):
    w = np.clip(w, 0, None)
    s = w.sum()
    return w / s if s > 0 else np.full(N_ASSETS, 1 / N_ASSETS)

def fitness(w):
    ret = float(w @ MU)
    risk = float(np.sqrt(w @ COV @ w))
    return (ret - RF) / risk              # Sharpe ratio

def tournament(pop, fit, k=3):
    idx = rng.choice(len(pop), k, replace=False)
    return pop[idx[np.argmax(fit[idx])]]

def arithmetic_crossover(p1, p2):
    a = rng.random()
    return repair(a * p1 + (1 - a) * p2), repair(a * p2 + (1 - a) * p1)

def mutate(w):
    if rng.random() < MUTATION_RATE:
        w = w + rng.normal(0, 0.05, N_ASSETS)
    return repair(w)

def ga():
    pop = np.array([repair(rng.random(N_ASSETS)) for _ in range(POP_SIZE)])
    best_w, best_f = None, -np.inf
    for gen in range(1, GENERATIONS + 1):
        fit = np.array([fitness(w) for w in pop])
        order = np.argsort(-fit)
        if fit[order[0]] > best_f:
            best_f, best_w = fit[order[0]], pop[order[0]].copy()
        new = [pop[i].copy() for i in order[:ELITES]]
        while len(new) < POP_SIZE:
            p1, p2 = tournament(pop, fit), tournament(pop, fit)
            if rng.random() < CROSSOVER_RATE:
                c1, c2 = arithmetic_crossover(p1, p2)
            else:
                c1, c2 = p1.copy(), p2.copy()
            new += [mutate(c1), mutate(c2)]
        pop = np.array(new[:POP_SIZE])
        if gen == 1 or gen % 20 == 0:
            print(f"Generation {gen:3d} | Best Sharpe ratio: {best_f:.4f}")
    return best_w, best_f

if __name__ == "__main__":
    w, f = ga()
    print("\nOptimal weights:")
    for i, x in enumerate(w, 1):
        print(f"  Stock {i}: {100 * x:6.2f} %")
    print(f"Expected return : {w @ MU:.4f}")
    print(f"Portfolio risk  : {np.sqrt(w @ COV @ w):.4f}")
    print(f"Sharpe ratio    : {f:.4f}")
