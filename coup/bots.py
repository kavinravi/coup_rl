"""Scripted opponents. They are yardsticks for training, not training data.

Each one sees only what its seat could see: its own cards, face-up cards, coins and claims.
"""
import numpy as np
from numba import njit, prange

from coup import engine as E
from coup.engine import (AMBASSADOR, ASSASSIN, CAPTAIN, CONTESSA, DUKE, CARD, CHALLENGE, COINS, HAND, LOST, N, PASS,
                         PHASE, TO_ACT, _rand_below, influence)

RANDOM, HONEST, TAXMAN, SKEPTIC, SOLID = range(5)
NAMES = ["random", "honest", "taxman", "skeptic", "solid"]
# random   any legal move
# honest   never bluffs, challenges only claims it knows are impossible
# taxman   always claims Duke, coups at 7, claims whatever block it needs
# skeptic  honest, but challenges 40% of the time
# solid    bluffs sometimes, counts cards, challenges unlikely claims

# How much each role is worth keeping
_VALUE = np.array([5, 4, 3, 1, 2])


@njit(cache=True)
def role_claimed_by(a):
    if a == E.TAX or a == E.BLOCK_DUKE: return DUKE
    if a == E.EXCHANGE or a == E.BLOCK_AMBASSADOR: return AMBASSADOR
    if E.STEAL <= a < E.ASSASSINATE or a == E.BLOCK_CAPTAIN: return CAPTAIN
    if E.ASSASSINATE <= a < E.COUP: return ASSASSIN
    if a == E.BLOCK_CONTESSA: return CONTESSA
    return -1


@njit(cache=True)
def _threat(st, me):
    """Relative index (0-2) of the most dangerous living opponent: most cards, then most coins."""
    n, best, best_score = st[N], 0, -1
    for k in range(n - 1):
        p = (me + k + 1) % n
        if influence(st, p) > 0:
            score = 100 * influence(st, p) + st[COINS + p]
            if score > best_score:
                best, best_score = k, score
    return best


@njit(cache=True)
def _richest(st, me):
    n, best, most = st[N], 0, -1
    for k in range(n - 1):
        p = (me + k + 1) % n
        if influence(st, p) > 0 and st[COINS + p] > most:
            best, most = k, st[COINS + p]
    return best, most


@njit(cache=True)
def _unplaced(st, me, role):
    """Copies of `role` that could still be in someone else's hand."""
    left = 3 - st[HAND + 5 * me + role]
    for p in range(st[N]):
        left -= st[LOST + 5 * p + role]
    return left


@njit(cache=True)
def _chance_holds(st, me, p, role):
    """Chance that p was dealt at least one `role`, ignoring everything they have said."""
    unseen = 15 - influence(st, me)
    for q in range(st[N] * 5):
        unseen -= st[LOST + q]
    copies, miss = _unplaced(st, me, role), 1.0
    for i in range(influence(st, p)):
        miss *= max(0.0, (unseen - copies - i) / (unseen - i))
    return 1.0 - miss


@njit(cache=True)
def _main_action(st, rng, me, kind):
    coins = st[COINS + me]
    has = lambda r: st[HAND + 5 * me + r] > 0
    chance = lambda pct: _rand_below(rng, 100) < pct
    bluff = 25 if kind == SOLID else 0
    threat = _threat(st, me)
    rich, most = _richest(st, me)
    if coins >= 7:
        return E.COUP + threat
    if kind == TAXMAN:
        return E.TAX
    if coins >= 3 and (has(ASSASSIN) or chance(bluff)):
        return E.ASSASSINATE + threat
    if has(DUKE):
        return E.TAX
    if most >= 2 and has(CAPTAIN):
        return E.STEAL + rich
    if kind == SOLID and chance(45):
        return E.TAX
    if most >= 2 and chance(bluff):
        return E.STEAL + rich
    if has(AMBASSADOR) and chance(60):
        return E.EXCHANGE
    return E.FOREIGN_AID if chance(50) else E.INCOME


@njit(cache=True)
def _challenge_or_pass(st, rng, me, kind, claimant, role):
    if _unplaced(st, me, role) == 0:
        return CHALLENGE
    pct = 0
    if kind == SKEPTIC:
        pct = 40
    elif kind == SOLID:
        p = _chance_holds(st, me, claimant, role)
        pct = 60 if p < 0.2 else 25 if p < 0.35 else 6
        if influence(st, me) == 1 and st[PHASE] == E.P_CHALLENGE:
            pct //= 2
    return CHALLENGE if _rand_below(rng, 100) < pct else PASS


@njit(cache=True)
def _block_or_pass(st, rng, me, kind):
    has = lambda r: st[HAND + 5 * me + r] > 0
    chance = lambda pct: _rand_below(rng, 100) < pct
    act = st[E.ACT]
    if act == E.K_AID:
        if has(DUKE) or (kind == TAXMAN) or (kind == SOLID and chance(15)): return E.BLOCK_DUKE
    elif act == E.K_STEAL:
        if has(CAPTAIN): return E.BLOCK_CAPTAIN
        if has(AMBASSADOR): return E.BLOCK_AMBASSADOR
        if kind == TAXMAN or (kind == SOLID and chance(35)): return E.BLOCK_CAPTAIN
    else:
        if has(CONTESSA) or kind == TAXMAN: return E.BLOCK_CONTESSA
        if kind == SOLID and (influence(st, me) == 1 or chance(35)): return E.BLOCK_CONTESSA
    return PASS


@njit(cache=True)
def act(st, rng, kind, mask):
    """The move bot `kind` makes for the player in TO_ACT."""
    me, ph = st[TO_ACT], st[PHASE]
    if kind == RANDOM:
        k = _rand_below(rng, mask.sum())
        for a in range(E.N_ACTIONS):
            k -= mask[a]
            if k < 0:
                return a
    if ph == E.P_ACTION:
        return _main_action(st, rng, me, kind)
    if ph == E.P_CHALLENGE:
        return _challenge_or_pass(st, rng, me, kind, st[E.CUR], E.claimed_role(st[E.ACT]))
    if ph == E.P_CHALLENGE_BLOCK:
        return _challenge_or_pass(st, rng, me, kind, st[E.BLOCKER], st[E.BLOCK_ROLE])
    if ph == E.P_BLOCK:
        return _block_or_pass(st, rng, me, kind)
    # Losing or returning a card: give up the least valuable, duplicates first
    best, best_score = CARD, 1000
    for r in range(5):
        if mask[CARD + r]:
            score = _VALUE[r] - (10 if st[HAND + 5 * me + r] > 1 else 0)
            if score < best_score:
                best, best_score = CARD + r, score
    return best


@njit(cache=True, parallel=True)
def act_many(st, rng, kinds, mask):
    """One move per game. Games where kinds[e] < 0 are left at 0 for the caller to fill in."""
    out = np.zeros(st.shape[0], np.int64)
    for e in prange(st.shape[0]):
        if kinds[e] >= 0 and st[e, PHASE] != E.P_OVER:
            out[e] = act(st[e], rng[e], kinds[e], mask[e])
    return out
