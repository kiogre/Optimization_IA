"""
GP-evolved cellular automaton for Othello using Nash equilibrium.

G just sees the neighbour and encodes a message to send. 
F decide the rule of the update by using the message and the characteristic of a square
R evaluates.

For now I'm using the Moore neighbourhood, but it can be expanded toa more queen like approach

list of 3 GP trees: [G, F, R].

At the beginning the cellular automata started with all 0s, then it has been decided to implement a version
where the initial state is the difference between own and opponent pieces on the board, so that the CA can see the current state of the board.
(and it can consider a good move independently from the turn).s

I started considering all the features of a cell but it generated bloats and didn't use them.
It is then added the flag to choose how many features to use.
"""
import argparse
import functools
import multiprocessing
import pickle
import random
import time

import numpy as np
from deap import algorithms, base, creator, gp, tools

from othello_rules.agents import Agent, RandomAgent, HumanPlayer
from othello_rules.othello_simulations import OthelloSimulation
from othello_rules.bitboard_utils import (
    get_player_board,
    make_move,
    possible_moves,
    get_moves_index,
)
from othello_rules.othello_gui import OthelloGui

from matrix_payoff import (
    solve_zero_sum_row,
    payoff,
    enumerate_openings,
    legal_moves,
    INIT,
)

# Configuration

MAX_HEIGHT = 6           # altezza massima di ogni albero
ARCH = "state_only_v3"   # versione dell'architettura, salvata nei pkl
TIEBREAK = "first"       # "first": argmax (prima mossa a pari valore); "random": a caso tra i migliori
FEATURE_MODE = "all"     # "all" | "corner" | "none"
CFG = {"T": 3, "radius": 1}

FULL = np.uint64(0xFFFFFFFFFFFFFFFF)
SHIFTS = np.arange(64, dtype=np.uint64)
ONE = np.uint64(1)

ALL_FEATURE_NAMES = ["corner", "xsq", "csq", "edge"]


def _static_flags():
    idx = np.arange(64)
    r, c = idx // 8, idx % 8
    corner = np.isin(idx, [0, 7, 56, 63])
    xsq = np.isin(idx, [9, 14, 49, 54])
    csq = np.isin(idx, [1, 6, 8, 15, 48, 55, 57, 62])
    edge = (r == 0) | (r == 7) | (c == 0) | (c == 7)
    return np.stack([corner, xsq, csq, edge], axis=-1).reshape(8, 8, 4).astype(float)


FULL_STATIC = _static_flags()

# Variabili dinamiche inizializzate da configure_features(...)
X_NAMES = list(ALL_FEATURE_NAMES)
D = len(X_NAMES)
STATIC = FULL_STATIC
G_ARGS = []
F_ARGS = []
R_ARGS = ["h0"]
PSET_G = None
PSET_F = None
PSET_R = None
PSETS = []
ARGS_BY_TREE = []
ROLES = ["G", "F", "R"]


def protected_division(a, b):
    a = np.asarray(a, dtype=float)
    b = np.asarray(b, dtype=float)
    valid = np.abs(b) > 1e-6
    return np.where(valid, a / np.where(valid, b, 1.0), 1.0)


def rand_const():
    return random.uniform(-1.0, 1.0)


def make_pset(name, arg_names):
    pset = gp.PrimitiveSet(name, len(arg_names))
    pset.renameArguments(**{f"ARG{i}": n for i, n in enumerate(arg_names)})
    for prim, pname in (
        (np.add, "add"), (np.subtract, "sub"), (np.multiply, "mul"),
        (protected_division, "pdiv"), (np.maximum, "max"), (np.minimum, "min"),
    ):
        pset.addPrimitive(prim, 2, name=pname)
    pset.addPrimitive(np.negative, 1, name="neg")
    pset.addEphemeralConstant("c", rand_const)
    return pset


def configure_features(mode: str):
    """Imposta le feature statiche attive ('all', 'corner', 'none') e ricostruisce i PrimitiveSet."""
    global FEATURE_MODE, X_NAMES, D, STATIC
    global G_ARGS, F_ARGS, R_ARGS, PSET_G, PSET_F, PSET_R, PSETS, ARGS_BY_TREE

    if mode not in ("all", "corner", "none"):
        raise ValueError(f"Modalita' feature non valida: {mode!r}")

    FEATURE_MODE = mode
    if mode == "all":
        idxs = [0, 1, 2, 3]
    elif mode == "corner":
        idxs = [0]
    else:  # "none"
        idxs = []

    X_NAMES = [ALL_FEATURE_NAMES[i] for i in idxs]
    D = len(X_NAMES)
    STATIC = FULL_STATIC[..., idxs].copy() if D > 0 else np.zeros((8, 8, 0), dtype=float)

    G_ARGS = [f"{n}_j" for n in X_NAMES] + ["h0_j", "dy", "dx"]
    F_ARGS = list(X_NAMES) + ["h0", "a0"]
    R_ARGS = ["h0"]

    PSET_G = make_pset("G", G_ARGS)
    PSET_F = make_pset("F", F_ARGS)
    PSET_R = make_pset("R", R_ARGS)
    PSETS = [PSET_G, PSET_F, PSET_R]
    ARGS_BY_TREE = [G_ARGS, F_ARGS, R_ARGS]


configure_features(FEATURE_MODE)


# Cell state

def bits(bb):
    return ((np.uint64(bb) >> SHIFTS) & ONE).astype(np.float64).reshape(8, 8)


def build_state(board, pid, moves):
    """Per ogni mossa legale: flag statici X (M,8,8,D) e stato iniziale H0 (M,8,8)
    = own - opp sulla scacchiera DOPO la mossa (1 mia, -1 avversaria, 0 vuota)."""
    M = len(moves)
    X = np.broadcast_to(STATIC, (M, 8, 8, D)).copy()
    H0 = np.zeros((M, 8, 8))
    for i, move in enumerate(moves):
        nb = make_move(board, int(move), pid)
        own, opp = get_player_board(nb, pid)
        H0[i] = bits(own) - bits(opp)
    return X, H0


# Neighbourhood

@functools.lru_cache(maxsize=None)
def neighbourhood(r):
    '''
    Return the neighbourhood structure for a given radius along the 8 directions.
    If we have that the radius is 1, we obtain the Moore neighbouhood. It is decideded
    to use the Moore neighbourhood because it follows the rules of the game, where a piece can be placed in any direction.
    '''
    dirs = [(-1, -1), (-1, 0), (-1, 1), (0, -1), (0, 1), (1, -1), (1, 0), (1, 1)]
    offs = [(k * ddy, k * ddx) for ddy, ddx in dirs for k in range(1, r + 1)]
    padded = np.pad(np.ones((8, 8)), r)
    mask = np.stack(
        [padded[r + dy:r + dy + 8, r + dx:r + dx + 8] for dy, dx in offs], axis=-1
    )  # (8, 8, O)
    dy = np.array([o[0] for o in offs], dtype=float)
    dx = np.array([o[1] for o in offs], dtype=float)
    return offs, mask, dy, dx


def gather(A, r, offs):
    """A: (M, 8, 8, c) -> (M, 8, 8, O, c) con i vicini di ogni cella."""
    P = np.pad(A, ((0, 0), (r, r), (r, r), (0, 0)))
    return np.stack(
        [P[:, r + dy:r + dy + 8, r + dx:r + dx + 8] for dy, dx in offs], axis=3
    )


# GP creator & execution

if not hasattr(creator, "CAFitnessMax"):
    creator.create("CAFitnessMax", base.Fitness, weights=(1.0,))
if not hasattr(creator, "CAIndividual"):
    creator.create("CAIndividual", list, fitness=creator.CAFitnessMax)


def _ev(func, args, shape):
    with np.errstate(all="ignore"):
        out = func(*args)
    out = np.broadcast_to(np.asarray(out, dtype=float), shape)
    return np.nan_to_num(out, nan=0.0, posinf=1e6, neginf=-1e6)


def ca_values(funcs, X, H0, T, radius, ablate_neighbors=False):
    """funcs = (G_list, F_list, R). Restituisce V di forma (M,).

    X: flag statici (M,8,8,D); H0: stato iniziale own - opp (M,8,8).
    ablate_neighbors=True: G riceve (x_i, h_i) invece di (x_j, h_j) (solo diagnostica)."""
    Gf, Ff, Rf = funcs
    M = X.shape[0]
    offs, mask, dy, dx = neighbourhood(radius)
    O = len(offs)

    xc = [X[..., c] for c in range(D)]                  # (M,8,8)
    if D == 0:
        xj = []
    elif ablate_neighbors:
        xj = [X[..., c, None] for c in range(D)]        # (M,8,8,1)
    else:
        XN = gather(X, radius, offs)                    # (M,8,8,O,D)
        xj = [XN[..., c] for c in range(D)]             # (M,8,8,O)

    H = H0[..., None]                                   # (M,8,8,1)
    for _ in range(T):
        if ablate_neighbors:
            hj = H[..., 0, None]                        # (M,8,8,1)
        else:
            hj = gather(H, radius, offs)[..., 0]        # (M,8,8,O)

        g = np.tanh(_ev(Gf[0], xj + [hj, dy, dx], (M, 8, 8, O))) * mask
        A = g.sum(axis=3)                               # (M,8,8)

        H = np.tanh(_ev(Ff[0], xc + [H[..., 0], A], (M, 8, 8)))[..., None]

    r = np.clip(_ev(Rf, [H[..., 0]], (M, 8, 8)), -1e3, 1e3)
    return r.sum(axis=(1, 2))


def compile_individual(ind):
    comp = [gp.compile(t, ps) for t, ps in zip(ind, PSETS)]
    return [comp[0]], [comp[1]], comp[2]


# Agent and games against random

class CAAgent(Agent):

    def __init__(self, funcs, T=None, radius=None):
        super().__init__()
        self.funcs = funcs
        self.T = CFG["T"] if T is None else T
        self.radius = CFG["radius"] if radius is None else radius

    def get_move(self, board, events=None):
        own, opp = get_player_board(board, self.id)
        empty = FULL ^ (own | opp)
        moves = get_moves_index(possible_moves(own, opp, empty))
        if len(moves) == 0:
            return None
        X, H0 = build_state(board, self.id, moves)
        v = ca_values(self.funcs, X, H0, self.T, self.radius)
        if TIEBREAK == "random":
            best = np.flatnonzero(v >= v.max() - 1e-9)
            return int(moves[random.choice(list(best))])
        return int(moves[np.argmax(v)])

    def copy(self):
        return CAAgent(self.funcs, self.T, self.radius)


def play(funcs, agent_id, seed):
    """Una partita contro random; seed -> RandomAgent riproducibile."""
    py_state, np_state = random.getstate(), np.random.get_state()
    try:
        random.seed(seed + agent_id)
        np.random.seed((seed + agent_id) % (2**32))
        ca_agent, rnd = CAAgent(funcs), RandomAgent()
        players = (ca_agent, rnd) if agent_id == 1 else (rnd, ca_agent)
        winner = OthelloSimulation.simulate_game(players)
    finally:
        random.setstate(py_state)
        np.random.set_state(np_state)

    if winner == ca_agent.id:
        return 1.0
    if winner == 0:
        return 0.5
    return 0.0


def win_rate(ind, seeds):
    funcs = compile_individual(ind)
    total = 0.0
    for seed in seeds:
        seed = int(seed)
        total += play(funcs, 1, seed)
        total += play(funcs, 2, seed)
    return total / (2 * len(seeds))


# Genetic operators (more than a single tree)

toolbox = base.Toolbox()
toolbox.register("expr_mut", gp.genFull, min_=0, max_=2)


def make_individual():
    return creator.CAIndividual(
        gp.PrimitiveTree(gp.genHalfAndHalf(ps, min_=1, max_=3)) for ps in PSETS
    )


toolbox.register("individual", make_individual)
toolbox.register("population", tools.initRepeat, list, toolbox.individual)
toolbox.register("select", tools.selTournament, tournsize=3)


def mate(ind1, ind2):
    """Crossover albero con albero (stesso ruolo), con limite di altezza."""
    for i in range(len(ind1)):
        if random.random() < 0.5:
            a, b = toolbox.clone(ind1[i]), toolbox.clone(ind2[i])
            a, b = gp.cxOnePoint(a, b)
            if a.height <= MAX_HEIGHT and b.height <= MAX_HEIGHT:
                ind1[i], ind2[i] = a, b
    return ind1, ind2


def mutate(ind):
    """Mutazione uniforme di un albero scelto a caso."""
    i = random.randrange(len(ind))
    t = toolbox.clone(ind[i])
    (t,) = gp.mutUniform(t, expr=toolbox.expr_mut, pset=PSETS[i])
    if t.height <= MAX_HEIGHT:
        ind[i] = t
    return (ind,)


toolbox.register("mate", mate)
toolbox.register("mutate", mutate)


def n_nodes(ind):
    return sum(len(t) for t in ind)


def uses_neighbour_state(ind):
    return any(
        isinstance(n, gp.Terminal) and isinstance(n.value, str)
        and n.value == "h0_j"
        for n in ind[0]
    )


def uses_message(ind):
    return any(
        isinstance(n, gp.Terminal) and n.value == "a0"
        for n in ind[1]
    )


def uses_own_state(ind):
    return any(
        isinstance(n, gp.Terminal) and n.value == "h0"
        for n in ind[1]
    )


def describe(ind):
    lines = [f"  [features={FEATURE_MODE} -> {X_NAMES}]"]
    for role, tree, args in zip(ROLES, ind, ARGS_BY_TREE):
        used = sorted({n.value for n in tree
                       if isinstance(n, gp.Terminal) and n.value in args})
        lines.append(f"  {role}: {tree}")
        lines.append(f"      terminali usati: {used}")
    lines.append(f"  G legge lo stato dei vicini (h0_j): "
                 f"{'si' if uses_neighbour_state(ind) else 'NO'}")
    lines.append(f"  F legge il proprio stato h0: {'si' if uses_own_state(ind) else 'NO'}")
    lines.append(f"  F legge il messaggio a: {'si' if uses_message(ind) else 'NO'}")
    return "\n".join(lines)


# Payoff matrix

_AGENTS, _OPENINGS = [], []


def _pair_payoff(ij):
    i, j = ij
    return payoff(_AGENTS[i], _AGENTS[j], _OPENINGS)


def parallel_payoff_matrix(agents, openings, workers):
    """An intelligent implemetation to optimize the evaluation of a payoff matrix"""
    global _AGENTS, _OPENINGS
    _AGENTS, _OPENINGS = agents, openings
    n = len(agents)
    pairs = [(i, j) for i in range(n) for j in range(i + 1, n)]
    if workers > 1:
        ctx = multiprocessing.get_context("fork")
        with ctx.Pool(workers) as pool:
            vals = pool.map(_pair_payoff, pairs,
                            chunksize=max(1, len(pairs) // (workers * 8)))
    else:
        vals = [_pair_payoff(p) for p in pairs]
    A = np.zeros((n, n))
    for (i, j), v in zip(pairs, vals):
        A[i, j] = v
        A[j, i] = -v
    return A


def nash_mixture(A):
    p, _ = solve_zero_sum_row(A)
    p = np.clip(p, 0.0, None)
    return p / p.sum()


def sample_positions(n, rng):
    """Posizioni (board, turno) da partite casuali, con almeno 2 mosse legali."""
    out = []
    while len(out) < n:
        board, turn, passes = INIT, 1, 0
        while passes < 2:
            moves = legal_moves(board, turn)
            if len(moves) == 0:
                passes += 1
                turn = 3 - turn
                continue
            passes = 0
            if len(moves) >= 2 and rng.random() < 0.25:
                out.append((board, turn))
            board = make_move(board, int(rng.choice(moves)), turn)
            turn = 3 - turn
    return out[:n]


def quick_diag(ind, positions):
    """(frazione di posizioni con tutte le mosse pari,
        frazione di posizioni NON pari in cui l'argmax con T e con 3T coincide)."""
    funcs = compile_individual(ind)
    T, radius = CFG["T"], CFG["radius"]
    ties = nontied = agree = 0
    for board, turn in positions:
        moves = legal_moves(board, turn)
        X, H0 = build_state(board, turn, moves)
        v = ca_values(funcs, X, H0, T, radius)
        if np.ptp(v) < 1e-9:
            ties += 1
            continue
        nontied += 1
        v3 = ca_values(funcs, X, H0, 3 * T, radius)
        agree += int(np.argmax(v) == np.argmax(v3))
    n = max(len(positions), 1)
    return ties / n, (agree / nontied if nontied else float("nan"))


def diagnose(ind, n=200, seed=0):
    rng = np.random.default_rng(seed)
    funcs = compile_individual(ind)
    T, radius = CFG["T"], CFG["radius"]
    ties = changed = 0
    positions = sample_positions(n, rng)
    for board, turn in positions:
        moves = legal_moves(board, turn)
        X, H0 = build_state(board, turn, moves)
        v = ca_values(funcs, X, H0, T, radius)
        v0 = ca_values(funcs, X, H0, T, radius, ablate_neighbors=True)
        ties += int(np.ptp(v) < 1e-9)
        changed += int(np.argmax(v) != np.argmax(v0))
    tie_rate, agree = quick_diag(ind, positions)
    print(f"\nDiagnostica su {len(positions)} posizioni (>=2 mosse legali):")
    print(f"  tutte le mosse a pari valore (si sceglie la prima): {ties / len(positions):.1%}")
    print(f"  mossa scelta cambia togliendo l'info sui vicini:    {changed / len(positions):.1%}")
    print(f"  argmax(T) == argmax(3T) sulle posizioni non pari:   {agree:.1%}"
          "   (~100% => la dinamica nel tempo e' decorativa)")


# Save/load

def save_individual(ind, path):
    meta = {
        "arch": ARCH,
        "features": FEATURE_MODE,
        "T": CFG["T"],
        "radius": CFG["radius"],
    }
    with open(path, "wb") as f:
        pickle.dump({"individual": ind, "meta": meta}, f)


def load_individual(path):
    with open(path, "rb") as f:
        obj = pickle.load(f)
    meta = obj["meta"]
    if meta.get("arch") != ARCH:
        raise SystemExit(
            f"Il pickle ha arch={meta.get('arch')!r}, questo file usa {ARCH!r}: "
            "i vecchi individui non sono compatibili (diversi terminali di G e F)."
        )
    saved_features = meta.get("features", "all")
    configure_features(saved_features)
    CFG["T"], CFG["radius"] = meta["T"], meta["radius"]
    return obj["individual"]


# Evolution

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--pop", type=int, default=40)
    parser.add_argument("--ngen", type=int, default=30)
    parser.add_argument("--kopen", type=int, default=6,
                        help="Aperture per generazione (2 partite per coppia ciascuna).")
    parser.add_argument("--heldout", type=int, default=30,
                        help="Seed per il controllo contro random (2 partite per seed).")
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--workers", type=int, default=1)
    parser.add_argument("--cxpb", type=float, default=0.8)
    parser.add_argument("--mutpb", type=float, default=0.4)
    parser.add_argument("--elite", type=int, default=2)
    parser.add_argument("--T", type=int, default=3, help="Passi del CA.")
    parser.add_argument("--radius", type=int, default=1,
                        help="Distanza massima lungo ciascuna delle 8 direzioni.")
    parser.add_argument("--features", choices=["all", "corner", "none"], default="all",
                        help="Flag statici da includere per cella: all, corner oppure none.")
    parser.add_argument("--tiebreak", choices=["first", "random"], default="first",
                        help="Spareggio tra mosse a pari valore.")
    parser.add_argument("--diag_n", type=int, default=30,
                        help="Posizioni per la diagnostica a ogni generazione (0 = off).")
    parser.add_argument("--out", type=str, default="best_individual_CA_state_v2.pkl")
    parser.add_argument("--gui", type=str, default=None,
                        help="Carica questo pkl e gioca contro l'umano.")
    args = parser.parse_args()

    global TIEBREAK
    TIEBREAK = args.tiebreak

    if args.gui:
        best = load_individual(args.gui)
        print(describe(best))
        OthelloGui(player1=CAAgent(compile_individual(best)),
                   player2=HumanPlayer()).run_game()
        return

    configure_features(args.features)
    CFG["T"], CFG["radius"] = args.T, args.radius

    random.seed(args.seed)
    rng = np.random.default_rng(args.seed)
    all_openings = enumerate_openings(4)
    heldout_seeds = rng.integers(2**31, size=args.heldout)

    population = toolbox.population(n=args.pop)
    best = None
    diag_pos = (sample_positions(args.diag_n, np.random.default_rng(12345))
                if args.diag_n > 0 else [])

    for generation in range(args.ngen + 1):
        t0 = time.time()
        idx = rng.choice(len(all_openings), size=args.kopen, replace=False)
        openings = [all_openings[i] for i in idx]

        agents = [CAAgent(compile_individual(i)) for i in population]
        A = parallel_payoff_matrix(agents, openings, args.workers)
        p = nash_mixture(A)
        raw = (A @ p)[:len(population)]

        for ind, f in zip(population, raw):
            ind.fitness.values = (float(f),)

        best = tools.selBest(population, 1)[0]
        support = int((p > 1e-6).sum())
        ho = win_rate(best, heldout_seeds)
        se = np.sqrt(max(ho * (1 - ho), 1e-9) / (2 * len(heldout_seeds)))
        diag = ""
        if diag_pos:
            tr, ag = quick_diag(best, diag_pos)
            diag = f"  pari {tr:.0%}  T=3T {ag:.0%}"
        print(f"gen {generation:3d}  supporto Nash {support}  "
              f"nodi best {n_nodes(best):3d}  vs random {ho:.3f} +/- {se:.3f}{diag}  "
              f"({time.time() - t0:.0f}s)", flush=True)

        if generation == args.ngen:
            break

        elite = [toolbox.clone(i) for i in tools.selBest(population, args.elite)]
        selected = toolbox.select(population, len(population) - args.elite)
        offspring = algorithms.varAnd(
            [toolbox.clone(i) for i in selected], toolbox, args.cxpb, args.mutpb
        )
        population = elite + offspring

    print("\nMiglior individuo (ultima gen.):")
    print(describe(best))
    diagnose(best)
    save_individual(best, args.out)


if __name__ == "__main__":
    main()