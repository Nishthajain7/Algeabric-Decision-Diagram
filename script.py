import itertools
import logging
import math
import statistics
import sys
import time

import matplotlib.pyplot as plt
from matplotlib.ticker import FuncFormatter
from dd.autoref import BDD


COLORS = ["R", "B"]
RANKS = [1, 2]
NUM_TRIALS = 10
NUM_HINTS = 5
CARDS_PER_PLAYER = 2
PLAYER_COUNTS = (2, 3, 4, 10, 25, 50, 100, 200, 500)
MAX_EXPLICIT_PLAYERS = 4

LOGGER = logging.getLogger("sym_hanabi")


def configure_bdd(bdd):
    bdd.configure(reordering=False)


def generate_states(num_cards):
    cards = [(color, rank) for color in COLORS for rank in RANKS]
    return list(itertools.product(cards, repeat=num_cards))


def explicit_update(states, step):
    if step % 2 == 0:
        return [state for state in states if state[0][0] == "R"]
    return [state for state in states if state[1][1] == 1]


def benchmark_explicit(num_cards):
    states = generate_states(num_cards)
    trial_means = []

    for _ in range(NUM_TRIALS):
        current = states
        hint_times = []
        for step in range(NUM_HINTS):
            start = time.perf_counter()
            current = explicit_update(current, step)
            hint_times.append((time.perf_counter() - start) * 1000)
        trial_means.append(statistics.mean(hint_times))

    return statistics.mean(trial_means), statistics.stdev(trial_means), len(states)


def build_bdd(num_cards):
    sys.setrecursionlimit(max(sys.getrecursionlimit(), 8 * num_cards + 1000))
    bdd = BDD()
    configure_bdd(bdd)

    # Keep each card position's four vocabulary bits adjacent in the order.
    variables = [
        [f"C{i}_R1", f"C{i}_R2", f"C{i}_B1", f"C{i}_B2"]
        for i in range(num_cards)
    ]
    bdd.declare(*(variable for group in variables for variable in group))

    prior = bdd.true
    for vars_i in variables:
        at_least_one = bdd.false
        for variable in vars_i:
            at_least_one = bdd.apply("or", at_least_one, bdd.var(variable))

        at_most_one = bdd.true
        for first in range(len(vars_i)):
            for second in range(first + 1, len(vars_i)):
                both = bdd.apply(
                    "and", bdd.var(vars_i[first]), bdd.var(vars_i[second])
                )
                at_most_one = bdd.apply("and", at_most_one, bdd.apply("not", both))

        constraint = bdd.apply("and", at_least_one, at_most_one)
        prior = bdd.apply("and", prior, constraint)

    return bdd, prior, variables


def build_evidence(bdd, variables, step):
    if step % 2 == 0:
        vars_i = variables[0]
        return bdd.apply("or", bdd.var(vars_i[0]), bdd.var(vars_i[1]))
    vars_i = variables[1]
    return bdd.apply("or", bdd.var(vars_i[0]), bdd.var(vars_i[2]))


def count_nodes(bdd, root):
    visited = set()
    stack = [root]
    while stack:
        node = stack.pop()
        if node in visited:
            continue
        visited.add(node)
        if node == bdd.true or node == bdd.false:
            continue
        _, low, high = bdd.succ(node)
        stack.extend((low, high))
    return len(visited)


def benchmark_bdd(num_cards):
    construction_times = []
    hint_times_by_trial = []
    node_count_prior = 0
    node_count_posterior = 0

    for trial in range(NUM_TRIALS):
        start = time.perf_counter()
        bdd, prior, variables = build_bdd(num_cards)
        construction_times.append((time.perf_counter() - start) * 1000)

        current = prior
        hint_times = []
        for step in range(NUM_HINTS):
            start = time.perf_counter()
            evidence = build_evidence(bdd, variables, step)
            current = bdd.apply("and", current, evidence)
            hint_times.append((time.perf_counter() - start) * 1000)
        hint_times_by_trial.append(statistics.mean(hint_times))

        if trial == NUM_TRIALS - 1:
            node_count_prior = count_nodes(bdd, prior)
            node_count_posterior = count_nodes(bdd, current)
        bdd.collect_garbage()

    return {
        "construction_mean_ms": statistics.mean(construction_times),
        "construction_std_ms": statistics.stdev(construction_times),
        "update_mean_ms": statistics.mean(hint_times_by_trial),
        "update_std_ms": statistics.stdev(hint_times_by_trial),
        "bdd_nodes_prior": node_count_prior,
        "bdd_nodes_posterior": node_count_posterior,
    }


def format_scientific_integer(value):
    digits = str(value)
    if len(digits) <= 6:
        return digits
    mantissa = digits[0] + "." + digits[1:4].rstrip("0")
    return rf"${mantissa}\times 10^{{{len(digits) - 1}}}$"


def format_ratio_scientific(numerator, denominator):
    log10_ratio = math.log10(numerator) - math.log10(denominator)
    exponent = math.floor(log10_ratio)
    mantissa = 10 ** (log10_ratio - exponent)
    return rf"${mantissa:.3f}\times 10^{{{exponent}}}$"


def run_experiments():
    results = []
    vocabulary_size = len(COLORS) * len(RANKS)

    print(
        f"Running {NUM_TRIALS} trials per configuration "
        f"({NUM_HINTS} sequential hints, {CARDS_PER_PLAYER} cards/player)..."
    )
    for players in PLAYER_COUNTS:
        num_cards = CARDS_PER_PLAYER * players
        state_count = vocabulary_size**num_cards
        bdd_stats = benchmark_bdd(num_cards)

        explicit_mean_ms = None
        explicit_std_ms = None
        if players <= MAX_EXPLICIT_PLAYERS:
            explicit_mean_ms, explicit_std_ms, enumerated_states = benchmark_explicit(
                num_cards
            )
            if enumerated_states != state_count:
                raise RuntimeError("Explicit enumeration disagrees with |V|^n.")

        results.append(
            {
                "players": players,
                "num_cards": num_cards,
                "states": state_count,
                "explicit_mean_ms": explicit_mean_ms,
                "explicit_std_ms": explicit_std_ms,
                **bdd_stats,
            }
        )
        print(
            f"N={players:>3}: BDD construction "
            f"{bdd_stats['construction_mean_ms']:.3f} ms; "
            f"SPT update {bdd_stats['update_mean_ms']:.6f} ms/hint"
        )

    return results


def print_table(results):
    lines = [
        r"\begin{tabular}{rrrrrrrr}",
        r"\toprule",
        r"$N$ & $n$ & $|S|$ & Prior nodes & Posterior nodes & "
        r"$|S|$/Posterior & Construction (ms) & SPT update (ms/hint) \\",
        r"\midrule",
    ]
    for result in results:
        update = (
            f"{result['update_mean_ms']:.4f} "
            rf"$\pm$ {result['update_std_ms']:.4f}"
        )
        lines.append(
            f"{result['players']} & {result['num_cards']} & "
            f"{format_scientific_integer(result['states'])} & "
            f"{result['bdd_nodes_prior']} & {result['bdd_nodes_posterior']} & "
            f"{format_ratio_scientific(result['states'], result['bdd_nodes_posterior'])} & "
            f"{result['construction_mean_ms']:.3f} & {update} " + r"\\"
        )
    lines.extend((r"\bottomrule", r"\end{tabular}"))
    table = "\n".join(lines)
    LOGGER.info("LaTeX-ready benchmark table:\n%s", table)
    print("\nLaTeX-ready benchmark table:\n" + table)


def create_scaling_figure(results):
    players = [result["players"] for result in results]
    log10_states = [
        result["num_cards"] * math.log10(len(COLORS) * len(RANKS))
        for result in results
    ]
    log10_posterior_nodes = [
        math.log10(result["bdd_nodes_posterior"]) for result in results
    ]

    plt.rcParams.update(
        {
            "font.family": "serif",
            "font.size": 8,
            "axes.labelsize": 8,
            "legend.fontsize": 7,
            "xtick.labelsize": 7,
            "ytick.labelsize": 7,
            "pdf.fonttype": 42,
            "ps.fonttype": 42,
        }
    )
    figure, (state_axis, time_axis) = plt.subplots(
        1, 2, figsize=(7.16, 3.25), constrained_layout=True
    )

    state_axis.plot(
        players,
        log10_states,
        color="tab:red",
        linestyle="--",
        label=r"Explicit state space $|S|=4^n$ (theoretical)",
    )
    state_axis.plot(
        players,
        log10_posterior_nodes,
        color="tab:blue",
        marker="o",
        markersize=3,
        label="Posterior BDD nodes (measured)",
    )
    state_axis.set_xscale("log")
    state_axis.set_xticks([2, 10, 25, 50, 100, 200, 500])
    state_axis.set_xticklabels(["2", "10", "25", "50", "100", "200", "500"])
    state_axis.yaxis.set_major_formatter(
        FuncFormatter(lambda value, _: rf"$10^{{{value:g}}}$")
    )
    state_axis.set_xlabel("Number of players, $N$")
    state_axis.set_ylabel("State space / BDD nodes (log scale)")
    state_axis.grid(True, which="both", linewidth=0.4, alpha=0.45)
    state_axis.legend(loc="upper left", frameon=False)
    state_axis.set_title("(a) State-space scaling")

    update_means = [result["update_mean_ms"] for result in results]
    update_stds = [result["update_std_ms"] for result in results]
    lower_bounds = [
        max(mean - std, mean * 0.01)
        for mean, std in zip(update_means, update_stds)
    ]
    upper_bounds = [mean + std for mean, std in zip(update_means, update_stds)]
    time_axis.plot(
        players,
        update_means,
        color="tab:blue",
        marker="o",
        markersize=3,
        label="BDD SPT update",
    )
    time_axis.fill_between(
        players,
        lower_bounds,
        upper_bounds,
        color="tab:blue",
        alpha=0.2,
        linewidth=0,
        label=r"BDD $\pm 1$ std",
    )

    explicit_results = [
        result for result in results if result["explicit_mean_ms"] is not None
    ]
    explicit_players = [result["players"] for result in explicit_results]
    explicit_means = [result["explicit_mean_ms"] for result in explicit_results]
    explicit_stds = [result["explicit_std_ms"] for result in explicit_results]
    time_axis.plot(
        explicit_players,
        explicit_means,
        color="tab:orange",
        marker="s",
        markersize=3,
        label=f"Explicit baseline ($N\\leq{MAX_EXPLICIT_PLAYERS}$)",
    )
    time_axis.fill_between(
        explicit_players,
        [
            max(mean - std, mean * 0.01)
            for mean, std in zip(explicit_means, explicit_stds)
        ],
        [mean + std for mean, std in zip(explicit_means, explicit_stds)],
        color="tab:orange",
        alpha=0.18,
        linewidth=0,
    )
    time_axis.set_xscale("log")
    time_axis.set_yscale("log")
    time_axis.set_xticks([2, 10, 25, 50, 100, 200, 500])
    time_axis.set_xticklabels(["2", "10", "25", "50", "100", "200", "500"])
    time_axis.set_xlabel("Number of players, $N$")
    time_axis.set_ylabel("Mean time per hint (ms)")
    time_axis.grid(True, which="both", linewidth=0.4, alpha=0.45)
    time_axis.legend(loc="best", frameon=False)
    time_axis.set_title("(b) SPT update time")

    figure.savefig("fig_scaling.pdf", bbox_inches="tight")
    figure.savefig("fig_scaling.png", dpi=300, bbox_inches="tight")
    plt.close(figure)


if __name__ == "__main__":
    handler = logging.StreamHandler()
    handler.setFormatter(logging.Formatter("%(message)s"))
    LOGGER.addHandler(handler)
    LOGGER.setLevel(logging.INFO)
    LOGGER.propagate = False
    benchmark_results = run_experiments()
    print_table(benchmark_results)
    create_scaling_figure(benchmark_results)
    print("\nSaved fig_scaling.pdf and fig_scaling.png")
