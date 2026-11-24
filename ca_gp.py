"""
GP-evolved cellular automaton for Othello.

Per ogni afterstate (board dopo una mossa candidata):
  - stato fisso per cella x_i (own, opp, empty, flag posizione, mobilita')
  - canali continui h_i in R^K, inizializzati a 0
  - per t = 1..T:
        a_i^c = sum_{j in Moore_r(i)} tanh( G_c(x_i, h_i, x_j, h_j, dy, dx) )
        h_i^c = tanh( F_c(x_i, h_i, a_i) )
  - valore V = sum_i R(x_i, h_i^T)
La mossa scelta e' l'argmax di V sugli afterstate.

Individuo = lista di 2K+1 alberi GP: [G_0..G_{K-1}, F_0..F_{K-1}, R].
I vicini mancanti ai bordi sono mascherati (contributo esattamente 0).
"""

import argparse
import functools
import multiprocessing
import operator
import pickle
import random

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


# ----------------------------------------------------------------------------
# Configurazione
# ----------------------------------------------------------------------------

K = 2            # numero di canali continui evoluti (cambia qui)
MAX_HEIGHT = 6   # altezza massima di ogni albero
CFG = {"T": 3, "radius": 1}   # sovrascritti da riga di comando

FULL = np.uint64(0xFFFFFFFFFFFFFFFF)
SHIFTS = np.arange(64, dtype=np.uint64)
ONE = np.uint64(1)

X_NAMES = ["own", "opp", "emp", "corner", "xsq", "csq", "edge", "lg_own", "lg_opp"]
D = len(X_NAMES)


def _static_flags():
    idx = np.arange(64)
    r, c = idx // 8, idx % 8
    corner = np.isin(idx, [0, 7, 56, 63])
    xsq = np.isin(idx, [9, 14, 49, 54])
    csq = np.isin(idx, [1, 6, 8, 15, 48, 55, 57, 62])
    edge = (r == 0) | (r == 7) | (c == 0) | (c == 7)
    return np.stack([corner, xsq, csq, edge], axis=-1).reshape(8, 8, 4).astype(float)


STATIC = _static_flags()


# ----------------------------------------------------------------------------
# Stato per cella
# ----------------------------------------------------------------------------

def bits(bb):
    """Bitboard -> array 8x8 di 0/1 (bit i = cella i, riga = i // 8)."""
    return ((np.uint64(bb) >> SHIFTS) & ONE).astype(np.float64).reshape(8, 8)


def build_state(board, pid, moves):
    """Tensore (M, 8, 8, D): una riga per ogni afterstate."""
    M = len(moves)
    X = np.zeros((M, 8, 8, D))
    X[..., 3:7] = STATIC
    for i, move in enumerate(moves):
        nb = make_move(board, int(move), pid)
        own, opp = get_player_board(nb, pid)
        empty = FULL ^ (own | opp)
        X[i, ..., 0] = bits(own)
        X[i, ..., 1] = bits(opp)
        X[i, ..., 2] = bits(empty)
        X[i, ..., 7] = bits(possible_moves(own, opp, empty))
        X[i, ..., 8] = bits(possible_moves(opp, own, empty))
    return X


# ----------------------------------------------------------------------------
# Vicinato di Moore (raggio r), con maschera per i bordi
# ----------------------------------------------------------------------------

@functools.lru_cache(maxsize=None)
def neighbourhood(r):
    # Linee lunghe: 8 direzioni, celle a distanza 1..r lungo ciascuna.
    # r=1 coincide con Moore; in generale O = 8*r vicini.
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


# ----------------------------------------------------------------------------
# Primitive GP
# ----------------------------------------------------------------------------

def protected_division(a, b):
    a = np.asarray(a, dtype=float)
    b = np.asarray(b, dtype=float)
    valid = np.abs(b) > 1e-6
    return np.where(valid, a / np.where(valid, b, 1.0), 1.0)


def rand_const():
    return random.uniform(-1.0, 1.0)


G_ARGS = (
    [f"{n}_i" for n in X_NAMES] + [f"h{c}_i" for c in range(K)]
    + [f"{n}_j" for n in X_NAMES] + [f"h{c}_j" for c in range(K)]
    + ["dy", "dx"]
)
F_ARGS = list(X_NAMES) + [f"h{c}" for c in range(K)] + [f"a{c}" for c in range(K)]
R_ARGS = list(X_NAMES) + [f"h{c}" for c in range(K)]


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


PSET_G = make_pset("G", G_ARGS)
PSET_F = make_pset("F", F_ARGS)
PSET_R = make_pset("R", R_ARGS)
PSETS = [PSET_G] * K + [PSET_F] * K + [PSET_R]
ROLES = [f"G{c}" for c in range(K)] + [f"F{c}" for c in range(K)] + ["R"]

if not hasattr(creator, "FitnessMax"):
    creator.create("FitnessMax", base.Fitness, weights=(1.0,))
if not hasattr(creator, "Individual"):
    creator.create("Individual", list, fitness=creator.FitnessMax)


# ----------------------------------------------------------------------------
# Esecuzione del CA
# ----------------------------------------------------------------------------

def _ev(func, args, shape):
    with np.errstate(all="ignore"):
        out = func(*args)
    out = np.broadcast_to(np.asarray(out, dtype=float), shape)
    return np.nan_to_num(out, nan=0.0, posinf=1e6, neginf=-1e6)


def ca_values(funcs, X, T, radius):
    """funcs = (G_list, F_list, R). Restituisce V di forma (M,)."""
    Gf, Ff, Rf = funcs
    M = X.shape[0]
    offs, mask, dy, dx = neighbourhood(radius)
    O = len(offs)

    XN = gather(X, radius, offs)                       # (M,8,8,O,D)
    xi = [X[..., c, None] for c in range(D)]           # (M,8,8,1)
    xj = [XN[..., c] for c in range(D)]                # (M,8,8,O)
    xc = [X[..., c] for c in range(D)]                 # (M,8,8)

    H = np.zeros((M, 8, 8, K))
    for _ in range(T):
        HN = gather(H, radius, offs)                   # (M,8,8,O,K)
        hi = [H[..., c, None] for c in range(K)]
        hj = [HN[..., c] for c in range(K)]
        args_g = xi + hi + xj + hj + [dy, dx]

        A = []
        for c in range(K):
            g = np.tanh(_ev(Gf[c], args_g, (M, 8, 8, O))) * mask
            A.append(g.sum(axis=3))                    # (M,8,8)

        args_f = xc + [H[..., c] for c in range(K)] + A
        H = np.stack(
            [np.tanh(_ev(Ff[c], args_f, (M, 8, 8))) for c in range(K)], axis=-1
        )

    args_r = xc + [H[..., c] for c in range(K)]
    r = np.clip(_ev(Rf, args_r, (M, 8, 8)), -1e3, 1e3)
    return r.sum(axis=(1, 2))


def compile_individual(ind):
    comp = [gp.compile(t, ps) for t, ps in zip(ind, PSETS)]
    return comp[:K], comp[K:2 * K], comp[2 * K]


# ----------------------------------------------------------------------------
# Agente e partite
# ----------------------------------------------------------------------------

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
        X = build_state(board, self.id, moves)
        v = ca_values(self.funcs, X, self.T, self.radius)
        return int(moves[np.argmax(v)])

    def copy(self):
        return CAAgent(self.funcs, self.T, self.radius)


def play(funcs, agent_id, seed):
    """Una partita contro random; seed -> RandomAgent riproducibile (CRN)."""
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


def evaluate(ind, seeds):
    return (win_rate(ind, seeds),)


# ----------------------------------------------------------------------------
# Operatori genetici (multi-albero)
# ----------------------------------------------------------------------------

toolbox = base.Toolbox()
toolbox.register("expr_mut", gp.genFull, min_=0, max_=2)


def make_individual():
    return creator.Individual(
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


def describe(ind):
    return "\n".join(f"  {role}: {tree}" for role, tree in zip(ROLES, ind))


# ----------------------------------------------------------------------------
# Evoluzione
# ----------------------------------------------------------------------------

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--pop", type=int, default=60)
    parser.add_argument("--ngen", type=int, default=30)
    parser.add_argument("--pairs", type=int, default=12,
                        help="Seed per generazione (2 partite per seed).")
    parser.add_argument("--heldout", type=int, default=50)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--workers", type=int, default=1)
    parser.add_argument("--cxpb", type=float, default=0.8)
    parser.add_argument("--mutpb", type=float, default=0.4)
    parser.add_argument("--elite", type=int, default=2)
    parser.add_argument("--T", type=int, default=3, help="Passi del CA.")
    parser.add_argument("--radius", type=int, default=1, help="Raggio Moore.")
    parser.add_argument("--out", type=str, default="best_individual_CA_GP.pkl")
    parser.add_argument("--gui", type=str, default=None,
                        help="Se dato, carica questo pkl e gioca contro l'umano.")
    args = parser.parse_args()

    CFG["T"], CFG["radius"] = args.T, args.radius

    if args.gui:
        with open(args.gui, "rb") as f:
            best = pickle.load(f)
        OthelloGui(player1=CAAgent(compile_individual(best)),
                   player2=HumanPlayer()).run_game()
        return

    random.seed(args.seed)
    master_rng = np.random.default_rng(args.seed)
    heldout_seeds = master_rng.integers(2**31, size=args.heldout) + 2**31

    pool = None
    if args.workers > 1:
        pool = multiprocessing.Pool(args.workers)
        toolbox.register("map", pool.map)
    else:
        toolbox.register("map", map)

    try:
        population = toolbox.population(n=args.pop)

        for generation in range(args.ngen + 1):
            seeds = master_rng.integers(2**31, size=args.pairs)
            fitnesses = toolbox.map(
                functools.partial(evaluate, seeds=seeds), population
            )
            for ind, fit in zip(population, fitnesses):
                ind.fitness.values = fit

            best = tools.selBest(population, 1)[0]
            vals = np.array([ind.fitness.values[0] for ind in population])
            msg = (f"gen {generation:3d}  train mean {vals.mean():.3f} "
                   f"max {vals.max():.3f}")

            if generation % 5 == 0 or generation == args.ngen:
                ho = win_rate(best, heldout_seeds)
                se = np.sqrt(max(ho * (1 - ho), 1e-9) / (2 * len(heldout_seeds)))
                msg += f"  | held-out best {ho:.3f} +/- {se:.3f}"
            print(msg, flush=True)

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
    finally:
        if pool is not None:
            pool.close()
            pool.join()

    with open(args.out, "wb") as f:
        pickle.dump(best, f)


if __name__ == "__main__":
    main()