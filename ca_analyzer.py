"""
Viewer del CA evoluto: scacchiera + evoluzione del CA nel tempo.

Per la posizione corrente e per ciascuna mossa legale m, il CA viene eseguito
sulla scacchiera *dopo* m e si mostrano:

    A_t  messaggio aggregato (somma sui vicini di tanh(G)) al passo t
    H_t  stato della cella dopo F al passo t        (t = 1..T)
    R    mappa letta da R(H_T); il valore della mossa e' la somma della mappa
    H0   stato iniziale = posizione dopo la mossa (own = +1, opp = -1)

Mossa candidata mostrata: quella sotto il mouse; altrimenti quella scelta con
le frecce; altrimenti l'argmax (cioe' la mossa che giocherebbe il CA).
"""

import argparse
import os
import random
import sys

os.environ.setdefault("PYGAME_HIDE_SUPPORT_PROMPT", "1")

import numpy as np
import pygame

import ca_Nash_gp as ca_mod
from matrix_payoff import INIT, legal_moves
from othello_rules.bitboard_utils import make_move
from ca_Nash_gp import rand_const


# CA con traccia temporale

def ca_trace(funcs, X, H0, T, radius):
    """Stessa logica di ca_values, ma restituisce l'intera traiettoria temporale.

    Ritorna (Hs, As, R, V):
        Hs: lista di T+1 array (M,8,8)  (Hs[0] = stato iniziale own - opp)
        As: lista di T   array (M,8,8)  (messaggio aggregato a ogni passo)
        R : (M,8,8) mappa letta da R
        V : (M,) valore di ogni mossa = R.sum
    """
    Gf, Ff, Rf = funcs
    M = X.shape[0]
    D = X.shape[-1]
    offs, mask, dy, dx = ca_mod.neighbourhood(radius)
    O = len(offs)

    xc = [X[..., c] for c in range(D)]
    if D > 0:
        XN = ca_mod.gather(X, radius, offs)
        xj = [XN[..., c] for c in range(D)]
    else:
        xj = []

    H = H0[..., None]
    Hs, As = [H[..., 0].copy()], []
    for _ in range(T):
        hj = ca_mod.gather(H, radius, offs)[..., 0]
        g = np.tanh(ca_mod._ev(Gf[0], xj + [hj, dy, dx], (M, 8, 8, O))) * mask
        A = g.sum(axis=3)
        H = np.tanh(ca_mod._ev(Ff[0], xc + [H[..., 0], A], (M, 8, 8)))[..., None]
        As.append(A)
        Hs.append(H[..., 0].copy())

    R = np.clip(ca_mod._ev(Rf, [H[..., 0]], (M, 8, 8)), -1e3, 1e3)
    return Hs, As, R, R.sum(axis=(1, 2))


# Stato di gioco

def count(bb):
    return bin(int(bb)).count("1")


class Game:
    def __init__(self):
        self.reset()

    def reset(self):
        self.board, self.turn, self.last = INIT, 1, -1
        self.over, self.msg = False, ""
        self.stack = []
        self._normalize()

    def _normalize(self):
        """Gestisce i passaggi e la fine partita."""
        self.msg = ""
        if len(legal_moves(self.board, self.turn)) > 0:
            return
        if len(legal_moves(self.board, 3 - self.turn)) == 0:
            self.over = True
            return
        self.msg = f"{'Nero' if self.turn == 1 else 'Bianco'} passa"
        self.turn = 3 - self.turn

    def play(self, move):
        self.stack.append((self.board, self.turn, self.last, self.over))
        self.board = make_move(self.board, int(move), self.turn)
        self.last = int(move)
        self.turn = 3 - self.turn
        self._normalize()

    def undo(self):
        if self.stack:
            self.board, self.turn, self.last, self.over = self.stack.pop()
            self.msg = ""

    def key(self):
        return (int(self.board[0]), int(self.board[1]), self.turn)


# Disegno

BG = (30, 30, 34)
FG = (225, 225, 225)
DIM = (140, 140, 150)
GREEN = (0, 120, 90)
LINE = (20, 20, 20)
HILITE = (255, 210, 0)
RED = (230, 40, 40)


def heat_color(v, vmax):
    t = 0.0 if vmax <= 0 else max(-1.0, min(1.0, v / vmax))
    base = np.array([245.0, 245.0, 245.0])
    tgt = np.array([214.0, 60.0, 55.0]) if t >= 0 else np.array([45.0, 100.0, 175.0])
    return tuple(int(c) for c in base + (tgt - base) * abs(t))


def draw_heat(surf, font, small, grid, x, y, s, title, vmax, own, opp, pid):
    cell = s // 8
    surf.blit(font.render(title, True, FG), (x, y))
    y += 20
    for r in range(8):
        for c in range(8):
            rect = pygame.Rect(x + c * cell, y + r * cell, cell - 1, cell - 1)
            pygame.draw.rect(surf, heat_color(grid[r, c], vmax), rect)
            piece = 1 if own[r, c] > 0.5 else (2 if opp[r, c] > 0.5 else 0)
            if piece:
                is_black = (piece == 1) == (pid == 1)
                col = (25, 25, 25) if is_black else (252, 252, 252)
                pygame.draw.circle(surf, col, rect.center, max(2, cell // 5))
                pygame.draw.circle(surf, (110, 110, 110), rect.center, max(2, cell // 5), 1)
    surf.blit(small.render(f"scala  +/-{vmax:.3g}", True, DIM), (x, y + 8 * cell + 2))


def square_name(m):
    r, c = divmod(int(m), 8)
    return f"{'abcdefgh'[c]}{r + 1}"


def draw_board(surf, game, x0, y0, cs, moves, sel_move, hover_move):
    pygame.draw.rect(surf, GREEN, (x0, y0, 8 * cs, 8 * cs))
    for i in range(9):
        pygame.draw.line(surf, LINE, (x0 + i * cs, y0), (x0 + i * cs, y0 + 8 * cs), 2)
        pygame.draw.line(surf, LINE, (x0, y0 + i * cs), (x0 + 8 * cs, y0 + i * cs), 2)
    for pid, bb in ((1, game.board[0]), (2, game.board[1])):
        bb = int(bb)
        for i in range(64):
            if (bb >> i) & 1:
                r, c = divmod(i, 8)
                ctr = (x0 + c * cs + cs // 2, y0 + r * cs + cs // 2)
                pygame.draw.circle(surf, (25, 25, 25) if pid == 1 else (250, 250, 250), ctr, int(cs * 0.4))
    for m in moves:
        r, c = divmod(int(m), 8)
        ctr = (x0 + c * cs + cs // 2, y0 + r * cs + cs // 2)
        col = (25, 25, 25) if game.turn == 1 else (250, 250, 250)
        pygame.draw.circle(surf, col, ctr, int(cs * 0.12))
    if game.last >= 0:
        r, c = divmod(game.last, 8)
        pygame.draw.circle(surf, RED, (x0 + c * cs + cs // 2, y0 + r * cs + cs // 2), 6)
    if sel_move is not None:
        r, c = divmod(int(sel_move), 8)
        pygame.draw.rect(surf, HILITE, (x0 + c * cs, y0 + r * cs, cs, cs), 4)


def choose_ca_move(moves, v):
    if ca_mod.TIEBREAK == "random":
        best = np.flatnonzero(v >= v.max() - 1e-9)
        return int(moves[random.choice(list(best))])
    return int(moves[np.argmax(v)])


# Main

def main():
    setattr(sys.modules["__main__"], "rand_const", ca_mod.rand_const)
    ap = argparse.ArgumentParser()
    ap.add_argument("--pkl", required=True)
    ap.add_argument("--p1", default="human", choices=["human", "ca", "random"], help="Nero")
    ap.add_argument("--p2", default="ca", choices=["human", "ca", "random"], help="Bianco")
    ap.add_argument("--delay", type=int, default=700, help="ms tra le mosse in autoplay")
    ap.add_argument("--tiebreak", choices=["first", "random"], default=None,
                    help="Override dello spareggio a pari valore (default: quello del modulo)")
    ap.add_argument("--screenshot", default=None, help="salva un frame e esce (debug)")
    args = ap.parse_args()

    if args.tiebreak is not None:
        ca_mod.TIEBREAK = args.tiebreak

    ind = ca_mod.load_individual(args.pkl)  # ripristina features, CFG[T], CFG[radius]
    print(ca_mod.describe(ind))
    funcs = ca_mod.compile_individual(ind)
    T, radius = ca_mod.CFG["T"], ca_mod.CFG["radius"]
    feat_mode = ca_mod.FEATURE_MODE
    ctrl = {1: args.p1, 2: args.p2}

    pygame.init()
    W, H = 1300, 760
    screen = pygame.display.set_mode((W, H))
    pygame.display.set_caption(f"CA Othello viewer [{feat_mode}]")
    font = pygame.font.SysFont(None, 24)
    small = pygame.font.SysFont(None, 18)
    clock = pygame.time.Clock()

    BX, BY, CS = 20, 70, 64
    rows = T + 1
    S = min(140, (H - 90 - rows * 40) // rows)
    PX1, PX2 = 560, 560 + S + 25
    PX3 = PX2 + S + 40

    game = Game()
    cache = {}
    kb_sel, last_key = None, None
    auto, last_auto = False, 0

    def analyse():
        k = game.key()
        if k not in cache:
            moves = legal_moves(game.board, game.turn)
            X, H0 = ca_mod.build_state(game.board, game.turn, moves)
            cache[k] = (moves, H0) + ca_trace(funcs, X, H0, T, radius)
        return cache[k]

    running = True
    while running:
        step_req = False
        hover_move = None
        mx, my = pygame.mouse.get_pos()
        bc, br = (mx - BX) // CS, (my - BY) // CS
        if 0 <= bc < 8 and 0 <= br < 8:
            hover_move = br * 8 + bc

        if not game.over:
            moves, H0, Hs, As, R, V = analyse()
        else:
            moves = []

        if game.key() != last_key:
            kb_sel, last_key = None, game.key()

        for e in pygame.event.get():
            if e.type == pygame.QUIT:
                running = False
            elif e.type == pygame.KEYDOWN:
                if e.key == pygame.K_ESCAPE:
                    running = False
                elif e.key == pygame.K_SPACE:
                    step_req = True
                elif e.key == pygame.K_a:
                    auto = not auto
                elif e.key == pygame.K_u:
                    game.undo()
                    if ctrl[game.turn] != "human" and game.stack:
                        game.undo()
                elif e.key == pygame.K_r:
                    game.reset()
                elif e.key in (pygame.K_LEFT, pygame.K_RIGHT) and len(moves):
                    cur = kb_sel if kb_sel is not None else int(np.argmax(V))
                    kb_sel = (cur + (1 if e.key == pygame.K_RIGHT else -1)) % len(moves)
            elif e.type == pygame.MOUSEBUTTONDOWN and not game.over:
                if ctrl[game.turn] == "human" and hover_move in [int(m) for m in moves]:
                    game.play(hover_move)

        # mossa automatica
        if not game.over and ctrl[game.turn] != "human":
            now = pygame.time.get_ticks()
            if step_req or (auto and now - last_auto > args.delay):
                moves, H0, Hs, As, R, V = analyse()
                if ctrl[game.turn] == "ca":
                    game.play(choose_ca_move(moves, V))
                else:
                    game.play(random.choice(list(moves)))
                last_auto = now

        # ridisegno
        screen.fill(BG)
        moves_now = [] if game.over else list(legal_moves(game.board, game.turn))
        sel_idx = None
        if moves_now:
            moves, H0, Hs, As, R, V = analyse()
            idx_of = {int(m): i for i, m in enumerate(moves)}
            if hover_move in idx_of:
                sel_idx = idx_of[hover_move]
            elif kb_sel is not None:
                sel_idx = kb_sel
            else:
                sel_idx = int(np.argmax(V))

        sel_move = int(moves[sel_idx]) if sel_idx is not None else None
        draw_board(screen, game, BX, BY, CS, moves_now, sel_move, hover_move)

        b, w = count(game.board[0]), count(game.board[1])
        if game.over:
            res = "Pareggio" if b == w else ("Vince il Nero" if b > w else "Vince il Bianco")
            head = f"Fine partita - {res}"
        else:
            head = f"Turno: {'Nero' if game.turn == 1 else 'Bianco'} ({ctrl[game.turn]})"
        screen.blit(font.render(f"{head}     Nero {b} - Bianco {w}", True, FG), (BX, 20))
        if game.msg:
            screen.blit(font.render(game.msg, True, HILITE), (BX, 44))
        help_lines = [
            "click: gioca   SPAZIO: muove il CA   a: autoplay" + (" [ON]" if auto else ""),
            "frecce: cambia candidata   u: annulla   r: reset   ESC: esci",
            f"CA: features={feat_mode}, T={T}, raggio={radius}   (disco piccolo = mossa legale)",
        ]
        for i, t in enumerate(help_lines):
            screen.blit(small.render(t, True, DIM), (BX, BY + 8 * CS + 14 + i * 18))

        if sel_idx is not None:
            pid = game.turn
            h_init = H0[sel_idx]
            own, opp = (h_init > 0.5).astype(float), (h_init < -0.5).astype(float)
            screen.blit(font.render(
                f"Mossa: {square_name(sel_move)}   valore = {V[sel_idx]:.3f}", True, HILITE),
                (PX1, 20))
            screen.blit(small.render("messaggio A_t", True, DIM), (PX1, 46))
            screen.blit(small.render("stato H_t", True, DIM), (PX2, 46))
            for t in range(1, T + 1):
                y = 60 + (t - 1) * (S + 40)
                a_grid, h_grid = As[t - 1][sel_idx], Hs[t][sel_idx]
                draw_heat(screen, small, small, a_grid, PX1, y, S, f"A  t={t}",
                          max(float(np.abs(a_grid).max()), 1e-9), own, opp, pid)
                draw_heat(screen, small, small, h_grid, PX2, y, S, f"H  t={t}",
                          1.0, own, opp, pid)
            y = 60 + T * (S + 40)
            r_grid = R[sel_idx]
            draw_heat(screen, small, small, r_grid, PX1, y, S, "R(H_T), somma=valore",
                      max(float(np.abs(r_grid).max()), 1e-9), own, opp, pid)
            x_grid = own - opp
            draw_heat(screen, small, small, x_grid, PX2, y, S, "H0 = own-opp",
                      1.0, own, opp, pid)

            # lista valori
            screen.blit(small.render("Valori per mossa", True, DIM), (PX3, 46))
            order = np.argsort(-V)
            vmax = max(float(np.abs(V).max()), 1e-9)
            for k, i in enumerate(order[:24]):
                yy = 66 + k * 24
                if i == sel_idx:
                    pygame.draw.rect(screen, (60, 60, 20), (PX3 - 4, yy - 2, 300, 22))
                tag = "*" if k == 0 else " "
                screen.blit(small.render(f"{tag} {square_name(moves[i])}", True, FG), (PX3, yy + 2))
                bar = int(110 * abs(V[i]) / vmax)
                col = (214, 60, 55) if V[i] >= 0 else (45, 100, 175)
                pygame.draw.rect(screen, col, (PX3 + 50, yy + 3, bar, 12))
                screen.blit(small.render(f"{V[i]:.2f}", True, DIM), (PX3 + 170, yy + 2))
            screen.blit(small.render("* = mossa scelta dal CA (argmax)", True, DIM), (PX3, 66 + 24 * 24 + 4))

        pygame.display.flip()
        if args.screenshot:
            pygame.image.save(screen, args.screenshot)
            break
        clock.tick(30)

    pygame.quit()


if __name__ == "__main__":
    setattr(sys.modules["__main__"], "rand_const", rand_const)
    main()