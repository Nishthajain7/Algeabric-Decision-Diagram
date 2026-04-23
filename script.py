import itertools
import time
import statistics
from dd.autoref import BDD

# CONFIG

COLORS = ['R', 'B']
RANKS = [1, 2]

NUM_TRIALS = 10
NUM_HINTS = 5


# BASELINE (Explicit)

def generate_states(num_cards):
    cards = [(c, r) for c in COLORS for r in RANKS]
    return list(itertools.product(cards, repeat=num_cards))


def explicit_update(states, step):
    if step % 2 == 0:
        return [s for s in states if s[0][0] == 'R']
    else:
        return [s for s in states if s[1][1] == 1]


def benchmark_explicit(num_cards):
    states = generate_states(num_cards)

    times = []
    for _ in range(NUM_TRIALS):
        current = states

        start = time.perf_counter()

        for step in range(NUM_HINTS):
            current = explicit_update(current, step)
            if not current:
                break

        end = time.perf_counter()
        times.append((end - start) * 1000)

    return statistics.mean(times), len(states)


# BDD MODEL (Symbolic)

def build_bdd(num_cards):
    bdd = BDD()

    order = []
    for i in range(num_cards):
        order.extend([f"C{i}_R1", f"C{i}_R2", f"C{i}_B1", f"C{i}_B2"])

    bdd.declare(*order)

    variables = []
    for i in range(num_cards):
        vars_i = [f"C{i}_R1", f"C{i}_R2", f"C{i}_B1", f"C{i}_B2"]
        variables.append(vars_i)

    prior = bdd.true

    for vars_i in variables:
        at_least_one = bdd.false
        for v in vars_i:
            at_least_one = bdd.apply('or', at_least_one, bdd.var(v))

        at_most_one = bdd.true
        for a in range(len(vars_i)):
            for b in range(a + 1, len(vars_i)):
                vi = bdd.var(vars_i[a])
                vj = bdd.var(vars_i[b])
                both = bdd.apply('and', vi, vj)
                at_most_one = bdd.apply('and', at_most_one, bdd.apply('not', both))

        constraint = bdd.apply('and', at_least_one, at_most_one)
        prior = bdd.apply('and', prior, constraint)

    return bdd, prior, variables


def build_evidence(bdd, variables, step):
    if step % 2 == 0:
        vars0 = variables[0]
        return bdd.apply('or', bdd.var(vars0[0]), bdd.var(vars0[1]))
    else:
        vars1 = variables[1]
        return bdd.var(vars1[0])  # R1 only
    

def count_nodes(bdd, u):
    visited = set()
    stack = [u]

    while stack:
        node = stack.pop()
        if node in visited:
            continue
        visited.add(node)

        if node == bdd.true or node == bdd.false:
            continue    

        var, low, high = bdd.succ(node)
        stack.append(low)
        stack.append(high)

    return len(visited)

def benchmark_bdd(num_cards):
    bdd, prior, variables = build_bdd(num_cards)

    times = []

    for _ in range(NUM_TRIALS):
        current = prior  # RESET each trial

        start = time.perf_counter()

        for step in range(NUM_HINTS):
            evidence = build_evidence(bdd, variables, step)
            current = bdd.apply('and', current, evidence)

        end = time.perf_counter()
        times.append((end - start) * 1000)

    avg_time = statistics.mean(times)

    node_count = count_nodes(bdd, current)
    bdd.collect_garbage()

    return avg_time, node_count

def run_experiments():
    results = []

    print("\nRunning benchmarks...\n")

    for cards_per_player in [2, 3, 4, 5]:
        num_cards = 2 * cards_per_player

        print(f"Config: {cards_per_player} cards/player ({num_cards} total cards)")

        # Explicit
        explicit_time, state_count = benchmark_explicit(num_cards)

        # BDD
        bdd_time, node_count = benchmark_bdd(num_cards)

        speedup = explicit_time / bdd_time if bdd_time > 0 else float('inf')
        compression = state_count / node_count if node_count > 0 else float('inf')

        results.append({
            "cards_per_player": cards_per_player,
            "states": state_count,
            "explicit_time": explicit_time,
            "bdd_time": bdd_time,
            "speedup": speedup,
            "bdd_nodes": node_count,
            "compression": compression
        })

    return results

def print_table(results):
    print("\n=== RESULTS ===\n")
    print(f"{'Cards/Player':<15}{'States':<12}{'Explicit(ms)':<15}{'BDD(ms)':<12}{'Speedup':<12}{'BDD Nodes':<10}{'Compression':<12}")

    for r in results:
        print(f"{r['cards_per_player']:<15}"
              f"{r['states']:<12}"
              f"{r['explicit_time']:<15.3f}"
              f"{r['bdd_time']:<12.6f}"
              f"{r['speedup']:<12.2f}"
              f"{r['bdd_nodes']:<10}"
              f"{r['compression']:<12.2f}")


# MAIN

if __name__ == "__main__":
    results = run_experiments()
    print_table(results)