"""Guests: opponents with human-like habits, a different personality every game.

There are two kinds. A scripted guest plays simply, from the list of habits below. A quirky guest is
a copy of our own network with its choices tilted, so it plays well but has a leak or two.

Self-play only ever meets itself, so it never learns to punish someone who lies all day or who calls
every claim. A guest is a short list of numbers (how often it lies about each role, how readily it
challenges, whether it holds a grudge...). The bot is never told them. It has to notice.

Like the scripted bots, a scripted guest uses only what its seat can see.
"""
from dataclasses import dataclass

import numpy as np
from numba import njit, prange

from coup import engine as E
from coup.bots import _chance_holds, _richest, _threat, _unplaced, role_claimed_by
from coup.engine import CARD, CHALLENGE, CLAIMS, COINS, HAND, N, PASS, PHASE, TO_ACT, _rand_below, influence

GUEST = 100  # stands for a guest in evaluate.play matchups

LIKE = 0         # [income, foreign aid, tax, exchange, steal, assassinate] how drawn it is to each move
LIE = 6          # [tax, exchange, steal, assassinate] how willing it is to make the claim without the card
BLOCK_LIE = 10   # [foreign aid, steal, assassination] chance of a fake block
BLOCK_TRUE = 13  # chance of blocking when it does hold the card
CALL = 14        # chance of challenging a claim
COUNTS = 15      # 0: challenges blindly, 1: scales it by how unlikely the claim is
GRUDGE = 16      # added to CALL each time the same player repeats the same claim
NOTICE = 17      # chance of calling a claim that its own cards and the face-up cards rule out
COUPS = 18       # chance per turn of a coup with 7-9 coins
FOCUS = 19       # chance of going for the strongest player instead of anyone
KEEP = 20        # [role] how much it wants to hold on to each card
SIZE = 25

# Quirks are added to the network's log-odds: +2 makes a move about 7 times as tempting as it was
Q_LIKE = 0       # [income, foreign aid, tax, exchange, steal, assassinate, coup]
Q_LIE = 7        # every claim it does not hold the card for
Q_BLOCK = 8      # every block
Q_CALL = 9       # challenging
QUIRKS = 10


@dataclass(eq=False)
class Quirky:
    """A network that plays with quirks made up afresh for every game, for evaluate.play matchups."""
    net: object


def roll(rng, m):
    """Make up m guests."""
    h = np.zeros((m, SIZE), np.float32)

    def spread(never, always):  # some at 0, some near 1, the rest anywhere in between
        u = rng.random(m)
        return np.where(u < never, 0.0, np.where(u < never + always, rng.uniform(0.9, 1.0, m), rng.random(m)))

    vary = lambda level, k: np.clip(level[:, None] * rng.uniform(0.4, 1.6, (m, k)), 0, 1)
    # Sensible priorities to vary around. Without them guests are too weak to teach the bot anything.
    h[:, LIKE:LIKE + 6] = np.array([0.05, 0.25, 2.0, 0.25, 1.2, 5.0]) * rng.lognormal(0, 0.8, (m, 6))
    honest = (rng.random(m) > 0.15)[:, None]  # some people never lie about anything
    h[:, LIE:LIE + 4] = vary(spread(0.12, 0.15), 4) * honest
    h[:, BLOCK_LIE:BLOCK_LIE + 3] = vary(spread(0.18, 0.1), 3) * honest
    h[:, BLOCK_TRUE] = rng.uniform(0.6, 1.0, m)
    h[:, CALL] = np.where(rng.random(m) < 0.3, 0.0, np.where(rng.random(m) < 0.15, rng.uniform(0.4, 1.0, m), rng.beta(1, 8, m)))
    h[:, COUNTS] = rng.uniform(0.2, 1.0, m)
    h[:, GRUDGE] = np.where(rng.random(m) < 0.5, 0.0, rng.uniform(0, 0.15, m))
    h[:, NOTICE] = rng.uniform(0.5, 1.0, m)
    h[:, COUPS] = rng.uniform(0.6, 1.0, m)
    h[:, FOCUS] = rng.uniform(0.3, 1.0, m)
    h[:, KEEP:KEEP + 5] = np.array([5, 4, 3, 1, 2]) + rng.normal(0, 1.0, (m, 5))
    return h


@njit(cache=True)
def _chance(rng, p):
    return _rand_below(rng, 10000) < p * 10000


@njit(cache=True)
def _aim(st, rng, me, h, first, mask):
    """Pick a target for the move that starts at `first`."""
    k = _richest(st, me)[0] if first == E.STEAL else _threat(st, me)
    if _chance(rng, h[FOCUS]):
        return first + k
    pick = _rand_below(rng, mask[first] + mask[first + 1] + mask[first + 2])
    for j in range(3):
        pick -= mask[first + j]
        if pick < 0:
            return first + j
    return first + k


@njit(cache=True)
def _main_action(st, rng, me, h, mask):
    coins = st[COINS + me]
    if coins >= 10 or (coins >= 7 and _chance(rng, h[COUPS])):
        return _aim(st, rng, me, h, E.COUP, mask)
    total, best, start = 0.0, E.INCOME, (E.INCOME, E.FOREIGN_AID, E.TAX, E.EXCHANGE, E.STEAL, E.ASSASSINATE)
    for i in range(6):  # weighted draw in one pass
        if i == 5 and coins < 3:
            continue
        w = h[LIKE + i]
        role = role_claimed_by(start[i])
        if role >= 0 and st[HAND + 5 * me + role] == 0:
            w *= h[LIE + i - 2]
        total += w
        if w > 0 and _chance(rng, w / total):
            best = start[i]
    return _aim(st, rng, me, h, best, mask) if best >= E.STEAL else best


@njit(cache=True)
def _challenge_or_pass(st, rng, me, h, claimant, role):
    if _unplaced(st, me, role) == 0:
        return CHALLENGE if _chance(rng, h[NOTICE]) else PASS
    p = h[CALL] + h[GRUDGE] * max(0, st[CLAIMS + 5 * claimant + role] - 1)
    unlikely = 1 - _chance_holds(st, me, claimant, role)
    p *= 1 - h[COUNTS] + h[COUNTS] * 1.5 * unlikely
    return CHALLENGE if _chance(rng, p) else PASS


@njit(cache=True)
def _block_or_pass(st, rng, me, h):
    has = lambda r: st[HAND + 5 * me + r] > 0
    act = st[E.ACT]
    if act == E.K_AID:
        i, a, truth = 0, E.BLOCK_DUKE, has(E.DUKE)
    elif act == E.K_STEAL:
        truth = has(E.CAPTAIN) or has(E.AMBASSADOR)
        captain = has(E.CAPTAIN) if truth else _chance(rng, 0.5)
        i, a = 1, E.BLOCK_CAPTAIN if captain else E.BLOCK_AMBASSADOR
    else:
        i, a, truth = 2, E.BLOCK_CONTESSA, has(E.CONTESSA)
    p = h[BLOCK_TRUE] if truth else h[BLOCK_LIE + i]
    if act == E.K_ASSASSINATE and influence(st, me) == 1:
        p = 1.0 if truth else p ** 0.5  # last card: far more tempted to claim a Contessa
    return a if _chance(rng, p) else PASS


@njit(cache=True)
def act(st, rng, h, mask):
    """The move a guest with habits `h` makes for the player in TO_ACT."""
    me, ph = st[TO_ACT], st[PHASE]
    if ph == E.P_ACTION:
        return _main_action(st, rng, me, h, mask)
    if ph == E.P_CHALLENGE:
        return _challenge_or_pass(st, rng, me, h, st[E.CUR], E.claimed_role(st[E.ACT]))
    if ph == E.P_CHALLENGE_BLOCK:
        return _challenge_or_pass(st, rng, me, h, st[E.BLOCKER], st[E.BLOCK_ROLE])
    if ph == E.P_BLOCK:
        return _block_or_pass(st, rng, me, h)
    best, best_score = CARD, 1e9
    for r in range(5):  # give up the card it values least; a duplicate is worth less
        if mask[CARD + r]:
            score = h[KEEP + r] - (2.5 if st[HAND + 5 * me + r] > 1 else 0.0)
            if score < best_score:
                best, best_score = CARD + r, score
    return best


@njit(cache=True, parallel=True)
def act_many(st, rng, which, mask, habits):
    """One move per marked game, using that game's row of habits. Other games are left at 0."""
    out = np.zeros(st.shape[0], np.int64)
    for e in prange(st.shape[0]):
        if which[e] and st[e, PHASE] != E.P_OVER:
            out[e] = act(st[e], rng[e], habits[e], mask[e])
    return out


def roll_quirks(rng, m):
    q = np.zeros((m, QUIRKS), np.float32)
    q[:, Q_LIKE:Q_LIKE + 7] = rng.normal(0, 0.7, (m, 7))
    q[:, Q_LIE] = rng.normal(0, 2.0, m)
    q[:, Q_BLOCK] = rng.normal(0, 1.0, m)
    q[:, Q_CALL] = rng.normal(0, 2.5, m)
    return q


@njit(cache=True, parallel=True)
def tilt(st, which, quirks):
    """What to add to the log-odds of each move, for the player to act in each marked game."""
    out = np.zeros((st.shape[0], E.N_ACTIONS), np.float32)
    for e in prange(st.shape[0]):
        if not which[e]:
            continue
        q, me = quirks[e], st[e, TO_ACT]
        for a in range(E.CARD):
            if a < E.PASS:
                out[e, a] = q[Q_LIKE + (a if a < E.STEAL else 4 + (a - E.STEAL) // 3)]
            elif a >= E.BLOCK_DUKE:
                out[e, a] = q[Q_BLOCK]
            role = role_claimed_by(a)
            if role >= 0 and st[e, HAND + 5 * me + role] == 0:
                out[e, a] += q[Q_LIE]
        out[e, CHALLENGE] = q[Q_CALL]
    return out
