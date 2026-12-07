import random
print("Name: Bharath M G   USN: 1BM25CS426")

EVENTS = ["Math Competition", "Science Exhibition", "Quiz Competition", "Sports Event"]
SLOTS = ["9:00 - 10:00", "10:00 - 11:00", "11:00 - 12:00", "12:00 - 13:00"]
N, GENES, NUM_SLOTS = 10, 4, 4
CROSSOVER_RATE, MUTATION_RATE, GENERATIONS = 0.8, 0.1, 30
random.seed(1)

def penalty(ch):
    return GENES - len(set(ch))              # number of duplicated time slots

def express(ch):                              # gene expression: genes -> timetable
    return {EVENTS[i]: SLOTS[g] for i, g in enumerate(ch)}

def select(pop):
    a, b = random.sample(pop, 2)
    return (a if penalty(a) <= penalty(b) else b)[:]

def crossover(p1, p2):
    if random.random() < CROSSOVER_RATE:
        k = random.randint(1, GENES - 1)
        return p1[:k] + p2[k:], p2[:k] + p1[k:]
    return p1[:], p2[:]

def mutate(ch):
    return [random.randrange(NUM_SLOTS) if random.random() < MUTATION_RATE else g for g in ch]

def gea():
    pop = [[random.randrange(NUM_SLOTS) for _ in range(GENES)] for _ in range(N)]
    best = min(pop, key=penalty)[:]
    for gen in range(1, GENERATIONS + 1):
        new = [best[:]]
        while len(new) < N:
            c1, c2 = crossover(select(pop), select(pop))
            new += [mutate(c1), mutate(c2)]
        pop = new[:N]
        cur = min(pop, key=penalty)
        if penalty(cur) < penalty(best):
            best = cur[:]
        print(f"Generation {gen:2d} | Best chromosome: {best} | Penalty: {penalty(best)}")
        if penalty(best) == 0:
            break
    return best

if __name__ == "__main__":
    b = gea()
    print("\nBest chromosome:", b, "| Penalty:", penalty(b))
    print("\nFinal timetable (expressed from genes):")
    for e, s in sorted(express(b).items(), key=lambda x: SLOTS.index(x[1])):
        print(f"  {s:15s} -> {e}")
