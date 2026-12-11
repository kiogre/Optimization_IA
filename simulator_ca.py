"""
Simulate a game between two CA agents, or between a CA agent and a human player.
Mostly used to test if the increase about the number of times of update of the CA (T) helps for the performance or not.
"""

import argparse
import pickle
import time
import numpy as np
import sys

from othello_rules.agents import Agent, RandomAgent
from othello_rules.bitboard_utils import (
    get_player_board,
    make_move,
    possible_moves,
    get_moves_index,
)
from othello_rules.othello_gui import OthelloGui

from matrix_payoff import INIT
from ca_Nash_gp import (
    FULL,
    SHIFTS,
    ONE,
    STATIC,
    compile_individual,
    ca_values,
    rand_const
)


def popcount(bb: np.uint64) -> int:
    return int(((np.uint64(bb) >> SHIFTS) & ONE).sum())


def idx_to_alg(move: int) -> str:
    """Converte indice 0..63 in notazione tipo D3."""
    r, c = divmod(int(move), 8)
    return f"{chr(ord('A') + c)}{r + 1}"


def build_state_with_mobility(board, pid, moves, use_mobility: bool):
    """Versione autonoma di build_state che rispetta il flag del singolo pkl."""
    M = len(moves)
    D = 9 if use_mobility else 7
    X = np.zeros((M, 8, 8, D), dtype=np.float64)
    X[..., 3:7] = STATIC
    for i, move in enumerate(moves):
        nb = make_move(board, int(move), pid)
        own, opp = get_player_board(nb, pid)
        empty = FULL ^ (own | opp)
        X[i, ..., 0] = ((np.uint64(own) >> SHIFTS) & ONE).astype(np.float64).reshape(8, 8)
        X[i, ..., 1] = ((np.uint64(opp) >> SHIFTS) & ONE).astype(np.float64).reshape(8, 8)
        X[i, ..., 2] = ((np.uint64(empty) >> SHIFTS) & ONE).astype(np.float64).reshape(8, 8)
        if use_mobility:
            X[i, ..., 7] = ((np.uint64(possible_moves(own, opp, empty)) >> SHIFTS) & ONE).astype(np.float64).reshape(8, 8)
            X[i, ..., 8] = ((np.uint64(possible_moves(opp, own, empty)) >> SHIFTS) & ONE).astype(np.float64).reshape(8, 8)
    return X


class StandaloneCAAgent(Agent):
    """Agente CA che porta con sé i propri iperparametri (T, radius, use_mobility).
    Permette di far scontrare due bot salvati con configurazioni diverse!"""

    def __init__(self, funcs, meta, name="CA_Bot", delay=0.0, verbose=False):
        super().__init__()
        self.funcs = funcs
        self.T = meta["T"]
        self.radius = meta["radius"]
        self.use_mobility = meta["use_mobility"]
        self.name = name
        self.delay = delay
        self.verbose = verbose

    def get_move(self, board, events=None):
        own, opp = get_player_board(board, self.id)
        empty = FULL ^ (own | opp)
        moves = get_moves_index(possible_moves(own, opp, empty))
        if len(moves) == 0:
            return None

        X = build_state_with_mobility(board, self.id, moves, self.use_mobility)
        v = ca_values(self.funcs, X, self.T, self.radius)
        best_idx = int(np.argmax(v))
        chosen = int(moves[best_idx])

        if self.verbose:
            ranked = sorted(
                [(idx_to_alg(m), float(val)) for m, val in zip(moves, v)],
                key=lambda x: x[1],
                reverse=True,
            )
            top_str = ", ".join(f"{m}:{val:+.3f}" for m, val in ranked[:4])
            print(f"  [{self.name} | P{self.id}] sceglie {idx_to_alg(chosen)}  "
                  f"(top mosse: {top_str})")

        if self.delay > 0:
            time.sleep(self.delay)
        return chosen

    def copy(self):
        return StandaloneCAAgent(
            self.funcs,
            {"T": self.T, "radius": self.radius, "use_mobility": self.use_mobility},
            name=self.name,
            delay=self.delay,
            verbose=self.verbose,
        )


def load_bot(spec: str, delay: float = 0.0, verbose: bool = False) -> Agent:
    """spec puo' essere 'random' oppure il path a un file .pkl."""
    if spec.lower() == "random":
        return RandomAgent()

    with open(spec, "rb") as f:
        obj = pickle.load(f)
    meta = obj["meta"]
    ind = obj["individual"]
    funcs = compile_individual(ind)
    label = f"{spec} (T={meta['T']}, r={meta['radius']})"
    return StandaloneCAAgent(funcs, meta, name=label, delay=delay, verbose=verbose)


def main():
    setattr(sys.modules["__main__"], "rand_const", rand_const)
    parser = argparse.ArgumentParser(description="Simula una partita tra 2 bot Othello.")
    parser.add_argument("--p1", type=str, required=True, help="Path .pkl per P1 oppure 'random'")
    parser.add_argument("--T1", type=int, default=-1, help="Numero di aggiornamenti della CA per P1")
    parser.add_argument("--p2", type=str, required=True, help="Path .pkl per P2 oppure 'random'")
    parser.add_argument("--T2", type=int, default=-1, help="Numero di aggiornamenti della CA per P2")
    parser.add_argument("--delay", type=float, default=0.0,
                        help="Pausa in secondi tra una mossa e l'altra per seguire la partita")
    parser.add_argument("--verbose", action="store_true",
                        help="Stampa le valutazioni v(m) assegnate dal CA alle mosse candidate")
    args = parser.parse_args()

    bot1 = load_bot(args.p1, delay=args.delay, verbose=args.verbose)
    bot2 = load_bot(args.p2, delay=args.delay, verbose=args.verbose)

    if args.T1 > 0:
        bot1.T = args.T1
    if args.T2 > 0:
        bot2.T = args.T2

    print(bot1.T)

    OthelloGui(player1=bot1, player2=bot2).run_game()


if __name__ == "__main__":
    main()