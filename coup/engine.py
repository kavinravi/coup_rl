"""Coup rules engine for 2-4 players. The rules are written down in RULES.md.

A game is one flat int16 array plus one uint64 of random state, so thousands of
games can be stepped in parallel by Numba. Field offsets are the constants below.

The deck is stored as counts per role instead of an ordered pile. Every return to
the deck is followed by a shuffle, so drawing at random from counts is equivalent.
"""
import numpy as np
from numba import njit, prange

MAX_PLAYERS = 4
MAX_TURNS = 200

DUKE, ASSASSIN, CAPTAIN, AMBASSADOR, CONTESSA = range(5)
ROLE_NAMES = ["Duke", "Assassin", "Captain", "Ambassador", "Contessa"]

# Moves. Targets are relative: STEAL + k targets the (k+1)-th seat after the actor.
INCOME, FOREIGN_AID, TAX, EXCHANGE = 0, 1, 2, 3
STEAL, ASSASSINATE, COUP = 4, 7, 10
PASS, CHALLENGE = 13, 14
BLOCK_DUKE, BLOCK_CAPTAIN, BLOCK_AMBASSADOR, BLOCK_CONTESSA = 15, 16, 17, 18
CARD = 19  # CARD + role: the card to lose, or to return during an exchange
N_ACTIONS = 24
EV_RETURN = 24  # shown in EV_ACTION for an exchange return: which card it was is private

# Kinds of main action (the ACT field)
K_INCOME, K_AID, K_TAX, K_EXCHANGE, K_STEAL, K_ASSASSINATE, K_COUP = range(7)

# Phases: what the player in TO_ACT is being asked
P_ACTION, P_CHALLENGE, P_BLOCK, P_CHALLENGE_BLOCK, P_LOSE, P_EXCHANGE, P_OVER = range(7)

# What to do next. The step functions return one of these and _run() loops on it.
# While someone picks a card to lose, the AFTER field remembers what follows.
THEN_END_TURN, THEN_BLOCK_STEP, THEN_RESOLVE, THEN_WAIT = range(4)

# State layout
N, PHASE, CUR, TO_ACT, ACT, TARGET, BLOCKER, BLOCK_ROLE = range(8)
AFTER, RETURNS, FIRST_RETURN, TURN, WINNER = range(8, 13)
# The last move made, and how it turned out if it was a challenge
EV_ACTOR, EV_ACTION, EV_RESULT, EV_ROLE = range(13, 17)
COINS = 17    # [player]
HAND = 21     # [player][role] face-down cards
LOST = 41     # [player][role] face-up cards
DECK = 61     # [role]
CLAIMS = 66   # [player][role] how often each player has claimed each role
STATE_SIZE = 86

CLAIM_NONE, CLAIM_TRUE, CLAIM_FALSE = 0, 1, 2  # EV_RESULT


def action_name(a):
    if a < STEAL: return ["Income", "Foreign Aid", "Tax", "Exchange"][a]
    if a < PASS: return ["Steal", "Assassinate", "Coup"][(a - STEAL) // 3] + f" +{(a - STEAL) % 3 + 1}"
    if a < CARD: return ["Pass", "Challenge", "Block (Duke)", "Block (Captain)", "Block (Ambassador)", "Block (Contessa)"][a - PASS]
    return ROLE_NAMES[a - CARD]


@njit(cache=True, inline="always")
def _rand_below(rng, n):
    """Uniform int in [0, n) from a splitmix64 stream."""
    rng[0] += np.uint64(0x9E3779B97F4A7C15)
    z = rng[0]
    z = (z ^ (z >> np.uint64(30))) * np.uint64(0xBF58476D1CE4E5B9)
    z = (z ^ (z >> np.uint64(27))) * np.uint64(0x94D049BB133111EB)
    z = z ^ (z >> np.uint64(31))
    return np.int64((z >> np.uint64(33)) % np.uint64(n))


@njit(cache=True)
def _draw(st, rng, p):
    left = 0
    for r in range(5):
        left += st[DECK + r]
    k = _rand_below(rng, left)
    for r in range(5):
        k -= st[DECK + r]
        if k < 0:
            st[DECK + r] -= 1
            st[HAND + 5 * p + r] += 1
            return


@njit(cache=True, inline="always")
def influence(st, p):
    c = 0
    for r in range(5):
        c += st[HAND + 5 * p + r]
    return c


@njit(cache=True)
def reset(st, rng, n):
    st[:] = 0
    st[N] = n
    st[ACT] = st[TARGET] = st[BLOCKER] = st[BLOCK_ROLE] = -1
    st[WINNER] = st[EV_ACTOR] = st[EV_ACTION] = st[EV_ROLE] = -1
    for r in range(5):
        st[DECK + r] = 3
    for p in range(n):
        st[COINS + p] = 2
        _draw(st, rng, p)
        _draw(st, rng, p)
    st[CUR] = st[TO_ACT] = _rand_below(rng, n)
    if n == 2:
        st[COINS + st[CUR]] = 1


@njit(cache=True)
def _next_alive(st, p):
    n = st[N]
    for k in range(1, n + 1):
        q = (p + k) % n
        if influence(st, q) > 0:
            return q
    return p


@njit(cache=True)
def _next_responder(st, claimant, after):
    """Next living seat after `after`, or -1 once we are back at the claimant."""
    n = st[N]
    q = (after + 1) % n
    while q != claimant:
        if influence(st, q) > 0:
            return q
        q = (q + 1) % n
    return -1


@njit(cache=True)
def _end_turn(st):
    st[ACT] = st[TARGET] = st[BLOCKER] = st[BLOCK_ROLE] = -1
    st[TURN] += 1
    if st[TURN] >= MAX_TURNS:
        st[PHASE] = P_OVER
        return
    st[CUR] = st[TO_ACT] = _next_alive(st, st[CUR])
    st[PHASE] = P_ACTION


@njit(cache=True)
def _lose(st, p, role):
    """Player p turns the given card face up."""
    st[HAND + 5 * p + role] -= 1
    st[LOST + 5 * p + role] += 1
    if influence(st, p) == 0:
        st[COINS + p] = 0
        alive, last = 0, -1
        for q in range(st[N]):
            if influence(st, q) > 0:
                alive += 1
                last = q
        if alive == 1:
            st[PHASE], st[WINNER] = P_OVER, last
            return THEN_WAIT
    return st[AFTER]


@njit(cache=True)
def _start_loss(st, p, after):
    """Player p must lose a card. With two cards they are always asked, even when both match:
    skipping the question would tell everyone that the other card is the same."""
    st[AFTER] = after
    if influence(st, p) == 1:
        for r in range(5):
            if st[HAND + 5 * p + r] > 0:
                return _lose(st, p, r)
    st[PHASE], st[TO_ACT] = P_LOSE, p
    return THEN_WAIT


@njit(cache=True)
def _block_step(st):
    """Every challenge to the action is settled; offer the block, if there is one."""
    p, k, t = st[CUR], st[ACT], st[TARGET]
    if k == K_AID:
        st[PHASE], st[TO_ACT] = P_BLOCK, _next_responder(st, p, p)
    elif k == K_STEAL or k == K_ASSASSINATE:
        if influence(st, t) == 0:
            return THEN_END_TURN
        st[PHASE], st[TO_ACT] = P_BLOCK, t
    else:
        return THEN_RESOLVE
    return THEN_WAIT


@njit(cache=True)
def _resolve(st, rng):
    """The pending action takes effect."""
    p, k, t = st[CUR], st[ACT], st[TARGET]
    if t >= 0 and influence(st, t) == 0:
        return THEN_END_TURN  # the target died bluffing a block
    if k == K_AID:
        st[COINS + p] += 2
    elif k == K_TAX:
        st[COINS + p] += 3
    elif k == K_STEAL:
        got = min(2, st[COINS + t])
        st[COINS + t] -= got
        st[COINS + p] += got
    elif k == K_ASSASSINATE:
        return _start_loss(st, t, THEN_END_TURN)
    elif k == K_EXCHANGE:
        _draw(st, rng, p)
        _draw(st, rng, p)
        st[PHASE], st[TO_ACT], st[RETURNS], st[FIRST_RETURN] = P_EXCHANGE, p, 2, 0
        return THEN_WAIT
    return THEN_END_TURN


@njit(cache=True)
def _run(st, rng, then):
    while then != THEN_WAIT:
        if then == THEN_BLOCK_STEP:
            then = _block_step(st)
        elif then == THEN_RESOLVE:
            then = _resolve(st, rng)
        else:
            _end_turn(st)
            then = THEN_WAIT


@njit(cache=True)
def _challenge(st, rng, challenger, claimant, role, if_true, if_false):
    """Settle a challenge. if_true / if_false say what follows the card loss."""
    st[EV_ROLE] = role
    if st[HAND + 5 * claimant + role] > 0:
        st[EV_RESULT] = CLAIM_TRUE
        st[HAND + 5 * claimant + role] -= 1
        st[DECK + role] += 1
        _draw(st, rng, claimant)
        return _start_loss(st, challenger, if_true)
    st[EV_RESULT] = CLAIM_FALSE
    return _start_loss(st, claimant, if_false)


@njit(cache=True)
def claimed_role(kind):
    if kind == K_TAX: return DUKE
    if kind == K_ASSASSINATE: return ASSASSIN
    if kind == K_STEAL: return CAPTAIN
    if kind == K_EXCHANGE: return AMBASSADOR
    return -1


@njit(cache=True)
def _next_or(st, claimant, p, then):
    """Player p passed: ask the next living seat, or carry on if nobody is left."""
    q = _next_responder(st, claimant, p)
    if q < 0:
        return then
    st[TO_ACT] = q
    return THEN_WAIT


@njit(cache=True)
def _declare(st, p, a):
    """Player p announces a main action. Costs are paid now."""
    if a < STEAL:
        kind, target = a, -1
    else:
        kind = K_STEAL + (a - STEAL) // 3
        target = (p + (a - STEAL) % 3 + 1) % st[N]
    st[ACT], st[TARGET] = kind, target
    role = claimed_role(kind)
    if role >= 0:
        st[CLAIMS + 5 * p + role] += 1
        if kind == K_ASSASSINATE:
            st[COINS + p] -= 3
        st[PHASE], st[TO_ACT] = P_CHALLENGE, _next_responder(st, p, p)
        return THEN_WAIT
    if kind == K_INCOME:
        st[COINS + p] += 1
        return THEN_END_TURN
    if kind == K_AID:
        return THEN_BLOCK_STEP
    st[COINS + p] -= 7
    return _start_loss(st, target, THEN_END_TURN)


@njit(cache=True)
def step(st, rng, a):
    """Apply move `a` for the player in TO_ACT. The move must be legal."""
    p, ph, cur = st[TO_ACT], st[PHASE], st[CUR]
    st[EV_ACTOR], st[EV_ACTION], st[EV_RESULT], st[EV_ROLE] = p, a, CLAIM_NONE, -1
    then = THEN_WAIT

    if ph == P_ACTION:
        then = _declare(st, p, a)

    elif ph == P_CHALLENGE:
        if a == PASS:
            then = _next_or(st, cur, p, THEN_BLOCK_STEP)
        else:
            role = claimed_role(st[ACT])
            if st[ACT] == K_ASSASSINATE and st[HAND + 5 * cur + role] == 0:
                st[COINS + cur] += 3
            then = _challenge(st, rng, p, cur, role, THEN_BLOCK_STEP, THEN_END_TURN)

    elif ph == P_BLOCK:
        if a != PASS:
            role = (DUKE, CAPTAIN, AMBASSADOR, CONTESSA)[a - BLOCK_DUKE]
            st[BLOCKER], st[BLOCK_ROLE] = p, role
            st[CLAIMS + 5 * p + role] += 1
            st[PHASE], st[TO_ACT] = P_CHALLENGE_BLOCK, _next_responder(st, p, p)
        elif st[ACT] == K_AID:
            then = _next_or(st, cur, p, THEN_RESOLVE)
        else:
            then = THEN_RESOLVE

    elif ph == P_CHALLENGE_BLOCK:
        if a == PASS:
            then = _next_or(st, st[BLOCKER], p, THEN_END_TURN)
        else:
            then = _challenge(st, rng, p, st[BLOCKER], st[BLOCK_ROLE], THEN_END_TURN, THEN_RESOLVE)

    elif ph == P_LOSE:
        then = _lose(st, p, a - CARD)

    elif ph == P_EXCHANGE:
        r = a - CARD
        st[HAND + 5 * p + r] -= 1
        st[DECK + r] += 1
        st[RETURNS] -= 1
        st[FIRST_RETURN] = r
        st[EV_ACTION] = EV_RETURN
        if st[RETURNS] == 0:
            then = THEN_END_TURN

    _run(st, rng, then)


@njit(cache=True)
def legal_mask(st, out):
    """Fill out[N_ACTIONS] with 1 for each legal move of the player in TO_ACT."""
    out[:] = 0
    p, ph = st[TO_ACT], st[PHASE]
    if ph == P_ACTION:
        n, coins = st[N], st[COINS + p]
        for k in range(n - 1):
            if influence(st, (p + k + 1) % n) > 0:
                out[COUP + k] = coins >= 7
                out[STEAL + k] = coins < 10
                out[ASSASSINATE + k] = 3 <= coins < 10
        if coins < 10:
            out[:STEAL] = 1
    elif ph == P_CHALLENGE or ph == P_CHALLENGE_BLOCK:
        out[PASS] = out[CHALLENGE] = 1
    elif ph == P_BLOCK:
        out[PASS] = 1
        if st[ACT] == K_AID:
            out[BLOCK_DUKE] = 1
        elif st[ACT] == K_STEAL:
            out[BLOCK_CAPTAIN] = out[BLOCK_AMBASSADOR] = 1
        else:
            out[BLOCK_CONTESSA] = 1
    elif ph == P_LOSE:
        for r in range(5):
            out[CARD + r] = st[HAND + 5 * p + r] > 0
    elif ph == P_EXCHANGE:
        # Returning X then Y equals Y then X, so offer cards in role order only.
        if st[RETURNS] == 1:
            for r in range(st[FIRST_RETURN], 5):
                out[CARD + r] = st[HAND + 5 * p + r] > 0
        else:
            above = 0
            for r in range(4, -1, -1):
                have = st[HAND + 5 * p + r]
                out[CARD + r] = have > 1 or (have > 0 and above > 0)
                above += have
