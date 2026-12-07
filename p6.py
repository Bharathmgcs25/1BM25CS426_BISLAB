import numpy as np
print("Name: Bharath M G   USN: 1BM25CS426")

R, C, ITERATIONS = 10, 10, 50
LB, UB = -5.12, 5.12
SIGMA0 = 0.5
rng = np.random.default_rng(2)

def rastrigin(p):
    x, y = p[..., 0], p[..., 1]
    return 20 + x**2 + y**2 - 10 * (np.cos(2 * np.pi * x) + np.cos(2 * np.pi * y))

def neighbours_best(grid, fit):
    best_pos = np.empty_like(grid)
    best_fit = np.full((R, C), np.inf)
    for dr, dc in [(-1, 0), (1, 0), (0, -1), (0, 1)]:       # von Neumann, wrap-around
        nf = np.roll(fit, (dr, dc), axis=(0, 1))
        npos = np.roll(grid, (dr, dc), axis=(0, 1))
        better = nf < best_fit
        best_fit = np.where(better, nf, best_fit)
        best_pos = np.where(better[..., None], npos, best_pos)
    return best_pos

def pca():
    grid = rng.uniform(LB, UB, (R, C, 2))
    fit = rastrigin(grid)
    print(f"Iteration  0 | best = {fit.min():.4f} | mean = {fit.mean():.4f}")
    for t in range(1, ITERATIONS + 1):
        sigma = SIGMA0 * (1 - t / ITERATIONS) + 0.001
        nb = neighbours_best(grid, fit)                        # synchronous update
        r = rng.random((R, C, 1))
        cand = grid + r * (nb - grid) + rng.normal(0, sigma, grid.shape)
        cand = np.clip(cand, LB, UB)
        cf = rastrigin(cand)
        better = cf < fit
        grid = np.where(better[..., None], cand, grid)
        fit = np.where(better, cf, fit)
        if t in (1, 2, 5, 10, 20, 40, 50):
            print(f"Iteration {t:2d} | best = {fit.min():.4f} | mean = {fit.mean():.4f}")
    k = np.unravel_index(fit.argmin(), fit.shape)
    return grid[k], fit[k]

if __name__ == "__main__":
    p, f = pca()
    print(f"\nBest solution: x = {p[0]:.4f}, y = {p[1]:.4f}")
    print(f"Best fitness : {f:.6f}   (true minimum is 0 at (0, 0))")
