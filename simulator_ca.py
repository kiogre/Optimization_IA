"""
Visualizza una partita tra due bot (CA GP con architettura state_only_v3 o RandomAgent),
sia tramite OthelloGui sia con log dettagliato mossa per mossa in console.
"""

import argparse
import pickle
import random
import sys
import time
import numpy as np

from othello_rules.agents import Agent, RandomAgent
from othello_rules.bitboard_utils import (
    get_player_board,
    make_move,
    possible_moves,
    get_moves_index,
)
from othello_rules.othello_gui import OthelloGui

from matrix_payoff import INIT
import ca_Nash_gp as ca_mod


def popcount(bb: np.uint64) -> int:
    return int(((np.uint64(bb) >> ca_mod.SHIFTS) & ca_mod.ONE).sum())


def idx_to_alg(move: int) -> str:
    """Converte indice 0..63 in notazione tipo D3."""
    r, c = divmod(int(move), 8)
    return f"{chr(ord('A') + c)}{r + 1}"


class StandaloneCAAgent(Agent):
    """Agente CA che porta con sé la propria configurazione (features, T, radius)."""

    def __init__(self, ind, meta, name="CA_Bot", delay=0.0, verbose=False):
        super().__init__()
        self.ind = ind
        self.meta = dict(meta)
        self.feature_mode = meta.get("features", "all")
        self.T = meta["T"]
        self.radius = meta["radius"]
        self.name = name
        self.delay = delay
        self.verbose = verbose

    def _activate_and_eval(self, board, pid, moves):
        """Ripristina la configurazione di questo agente prima di costruire lo stato e compilare/eseguire."""
        ca_mod.configure_features(self.feature_mode)
        funcs = ca_mod.compile_individual(self.ind)
        X, H0 = ca_mod.build_state(board, pid, moves)
        return ca_mod.ca_values(funcs, X, H0, self.T, self.radius)

    def get_move(self, board, events=None):
        own, opp = get_player_board(board, self.id)
        empty = ca_mod.FULL ^ (own | opp)
        moves = get_moves_index(possible_moves(own, opp, empty))
        if len(moves) == 0:
            return None

        v = self._activate_and_eval(board, self.id, moves)

        if ca_mod.TIEBREAK == "random":
            best = np.flatnonzero(v >= v.max() - 1e-9)
            chosen = int(moves[random.choice(list(best))])
        else:
            chosen = int(moves[int(np.argmax(v))])

        if self.verbose:
            ranked = sorted(
                [(idx_to_alg(m), float(val)) for m, val in zip(moves, v)],
                key=lambda x: x[1],
                reverse=True,
            )
            top_str = ", ".join(f"{m}:{val:+.3f}" for m, val in ranked[:4])
            print(
                f"  [{self.name} | P{self.id}] sceglie {idx_to_alg(chosen)}  "
                f"(top mosse: {top_str})"
            )

        if self.delay > 0:
            time.sleep(self.delay)
        return chosen

    def copy(self):
        return StandaloneCAAgent(
            self.ind,
            self.meta,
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

    meta = obj.get("meta", {})
    if meta.get("arch") != ca_mod.ARCH:
        raise SystemExit(
            f"Il pickle {spec!r} ha arch={meta.get('arch')!r}, atteso {ca_mod.ARCH!r}."
        )

    ind = obj["individual"]
    feat_mode = meta.get("features", "all")
    label = f"{spec} [feat={feat_mode}, T={meta['T']}, r={meta['radius']}]"
    return StandaloneCAAgent(ind, meta, name=label, delay=delay, verbose=verbose)


def main():
    setattr(sys.modules["__main__"], "rand_const", ca_mod.rand_const)

    parser = argparse.ArgumentParser(description="Visualizza una partita tra 2 bot Othello.")
    parser.add_argument("--p1", type=str, required=True, help="Path .pkl per P1 oppure 'random'")
    parser.add_argument("--p2", type=str, required=True, help="Path .pkl per P2 oppure 'random'")
    parser.add_argument("--T1", type=int, default=-1, help="Numero di passi di CA per P1")
    parser.add_argument("--T2", type=int, default=-1, help="Numero di passi di CA per P2")
    parser.add_argument("--mode", choices=["gui", "console"], default="console",
                        help="Usa OthelloGui oppure stampa la scacchiera in console")
    parser.add_argument("--delay", type=float, default=0.0,
                        help="Pausa in secondi tra una mossa e l'altra")
    parser.add_argument("--verbose", action="store_true",
                        help="Stampa le valutazioni v(m) assegnate dal CA alle mosse candidate")
    args = parser.parse_args()

    bot1 = load_bot(args.p1, delay=args.delay, verbose=args.verbose)
    bot2 = load_bot(args.p2, delay=args.delay, verbose=args.verbose)

    if args.T1 > 0:
        bot1.T = args.T1
    if args.T2 > 0:
        bot2.T = args.T2

    OthelloGui(player1=bot1, player2=bot2).run_game()

if __name__ == "__main__":
    main()