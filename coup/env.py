"""Observations, and many games of Coup stepped in parallel.

One "stream" is one seat of one game: the sequence of things that player sees.
Every seat gets an observation after every move, not only when it has to act, so a
recurrent policy can follow the whole game from that player's point of view.
"""
import numpy as np
from numba import njit, prange

from coup import engine as E
from coup.engine import (ACT, BLOCK_ROLE, BLOCKER, CLAIMS, COINS, CUR, EV_ACTION, EV_ACTOR, EV_RESULT, EV_ROLE,
                         HAND, LOST, N, PHASE, RETURNS, TARGET, TO_ACT, TURN)

# Observations are small integers in uint8. The model multiplies them by OBS_SCALE.
_LAYOUT = [  # (name, size, scale)
    ("table size", 3, 1), ("phase", 6, 1), ("I am asked", 1, 1), ("whose turn", 4, 1), ("who is asked", 4, 1),
    ("pending action", 7, 1), ("its target", 4, 1), ("blocker", 4, 1), ("block claims", 5, 1),
    ("cards left to return", 1, 1 / 2), ("turn", 1, 1 / 50),
    ("my cards", 5, 1 / 2), ("I hold", 5, 1), ("cards I cannot place", 5, 1 / 3),
    *[(f"player +{j} {name}", size, scale) for j in range(4) for name, size, scale in (
        ("cards left", 2, 1), ("coins", 1, 1 / 10), ("can afford 3 7 10", 3, 1), ("lost", 5, 1), ("claims", 5, 1 / 3))],
    ("last move by", 4, 1), ("last move", 15, 1), ("last move at", 4, 1), ("claim proven or caught", 2, 1), ("claim", 5, 1),
]
OBS_SIZE = sum(size for _, size, _ in _LAYOUT)
OBS_SCALE = np.concatenate([np.full(size, scale, np.float32) for _, size, scale in _LAYOUT])
HIDDEN_SIZE = 15  # what the other three seats really hold, [seat][role]


@njit(cache=True)
def encode(st, seat, out):
    """Everything player `seat` knows right now, with players counted from them."""
    out[:] = 0
    n, ph = st[N], st[PHASE]
    rel = lambda p: (p - seat) % n
    i = 0
    out[i + n - 2] = 1; i += 3
    if ph < 6: out[i + ph] = 1
    i += 6
    out[i] = st[TO_ACT] == seat; i += 1
    out[i + rel(st[CUR])] = 1; i += 4
    out[i + rel(st[TO_ACT])] = 1; i += 4
    if st[ACT] >= 0: out[i + st[ACT]] = 1
    i += 7
    if st[TARGET] >= 0: out[i + rel(st[TARGET])] = 1
    i += 4
    if st[BLOCKER] >= 0: out[i + rel(st[BLOCKER])] = 1
    i += 4
    if st[BLOCK_ROLE] >= 0: out[i + st[BLOCK_ROLE]] = 1
    i += 5
    out[i] = st[RETURNS]; i += 1
    out[i] = st[TURN]; i += 1

    for r in range(5):
        have, gone = st[HAND + 5 * seat + r], 0
        for p in range(n):
            gone += st[LOST + 5 * p + r]
        out[i + r] = have
        out[i + 5 + r] = have > 0
        out[i + 10 + r] = 3 - have - gone
    i += 15

    for j in range(n):
        p = (seat + j) % n
        left = 2
        for r in range(5):
            left -= st[LOST + 5 * p + r]
            out[i + 6 + r] = st[LOST + 5 * p + r]
            out[i + 11 + r] = min(st[CLAIMS + 5 * p + r], 9)
        coins = st[COINS + p]
        out[i], out[i + 1], out[i + 2] = left >= 1, left >= 2, coins
        out[i + 3], out[i + 4], out[i + 5] = coins >= 3, coins >= 7, coins >= 10
        i += 16
    i += 16 * (4 - n)

    a = st[EV_ACTION]
    if a >= 0:
        actor = st[EV_ACTOR]
        out[i + rel(actor)] = 1
        if a < E.STEAL: what = a
        elif a < E.PASS: what = E.K_STEAL + (a - E.STEAL) // 3
        elif a < E.CARD: what = a - E.PASS + 7
        elif a < E.EV_RETURN: what = 13
        else: what = 14
        out[i + 4 + what] = 1
        if E.STEAL <= a < E.PASS:
            out[i + 19 + rel(actor + (a - E.STEAL) % 3 + 1)] = 1
        if st[EV_RESULT] > 0:
            out[i + 23 + st[EV_RESULT] - 1] = 1
            out[i + 25 + st[EV_ROLE]] = 1


@njit(cache=True)
def encode_hidden(st, seat, out):
    """The other players' real cards. Training targets and critic input only, never the policy's."""
    out[:] = 0
    n = st[N]
    for j in range(1, n):
        for r in range(5):
            out[5 * (j - 1) + r] = st[HAND + 5 * ((seat + j) % n) + r]


@njit(cache=True, parallel=True)
def _observe(st, first, obs, hidden, alive, acting, mask):
    for e in prange(st.shape[0]):
        s0 = first[e]
        for p in range(st[e, N]):
            encode(st[e], p, obs[s0 + p])
            encode_hidden(st[e], p, hidden[s0 + p])
            alive[s0 + p] = E.influence(st[e], p) > 0
        acting[e] = s0 + st[e, TO_ACT]
        E.legal_mask(st[e], mask[e])


@njit(cache=True, parallel=True)
def _step(st, rng, first, actions, auto_reset, done, won):
    won[:] = 0
    for e in prange(st.shape[0]):
        done[e] = 0
        if st[e, PHASE] == E.P_OVER:
            continue
        E.step(st[e], rng[e], actions[e])
        if st[e, PHASE] == E.P_OVER:
            done[e] = 1
            if st[e, E.WINNER] >= 0:
                won[first[e] + st[e, E.WINNER]] = 1
            if auto_reset:
                E.reset(st[e], rng[e], st[e, N])


@njit(cache=True, parallel=True)
def _reset(st, rng, n_players, which):
    for e in prange(st.shape[0]):
        if which[e]:
            E.reset(st[e], rng[e], n_players[e])


class VecCoup:
    """Many independent games. Call observe(), choose env.mask-legal actions, call step()."""

    def __init__(self, n_players, seed=0, auto_reset=True):
        n = np.asarray(n_players, np.int64)
        self.n_players, self.auto_reset = n, auto_reset
        self.n_envs, self.n_streams = len(n), int(n.sum())
        self.first_stream = np.concatenate([[0], np.cumsum(n)[:-1]])
        self.stream_env = np.repeat(np.arange(self.n_envs), n)
        self.stream_seat = np.arange(self.n_streams) - self.first_stream[self.stream_env]

        self.st = np.zeros((self.n_envs, E.STATE_SIZE), np.int16)
        self.rng = np.random.default_rng(seed).integers(0, 2**63, (self.n_envs, 1)).astype(np.uint64)
        self.obs = np.zeros((self.n_streams, OBS_SIZE), np.uint8)
        self.hidden = np.zeros((self.n_streams, HIDDEN_SIZE), np.uint8)
        self.alive = np.zeros(self.n_streams, np.uint8)
        self.acting = np.zeros(self.n_envs, np.int64)            # stream that must move
        self.mask = np.zeros((self.n_envs, E.N_ACTIONS), np.uint8)
        self.done = np.zeros(self.n_envs, np.uint8)
        self.won = np.zeros(self.n_streams, np.uint8)
        self.restart(np.ones(self.n_envs, bool))

    def restart(self, which):
        """Abandon the marked games and deal new ones."""
        _reset(self.st, self.rng, self.n_players, which)

    def observe(self):
        """Refresh obs, hidden, alive, acting and mask in place."""
        _observe(self.st, self.first_stream, self.obs, self.hidden, self.alive, self.acting, self.mask)

    def step(self, actions):
        """Returns (done per game, won per stream). Finished games restart if auto_reset."""
        _step(self.st, self.rng, self.first_stream, actions, self.auto_reset, self.done, self.won)
        return self.done, self.won
