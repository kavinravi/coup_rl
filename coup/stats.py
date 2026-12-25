"""Counts what the learner does at the table, for the behaviour charts."""
import numpy as np
from numba import njit

from coup import engine as E
from coup.bots import role_claimed_by

KINDS = ["income", "foreign_aid", "tax", "exchange", "steal", "assassinate", "coup"]
CLAIMS = ["tax", "exchange", "steal", "assassinate", "block_aid", "block_steal", "block_assassinate"]
ACTIONS, CLAIMED, BLUFFED, ASKED, CHALLENGED, RIGHT, SIZE = 0, 7, 14, 21, 22, 23, 24


@njit(cache=True)
def tally(st, actions, count, out):
    """Add this step's moves to out[table size - 2]. Call before env.step()."""
    for e in range(st.shape[0]):
        if not count[e]:
            continue
        s, a, row = st[e], actions[e], out[st[e, E.N] - 2]
        ph, me = s[E.PHASE], s[E.TO_ACT]
        if ph == E.P_ACTION:
            row[ACTIONS + (a if a < E.STEAL else E.K_STEAL + (a - E.STEAL) // 3)] += 1
        if ph == E.P_CHALLENGE or ph == E.P_CHALLENGE_BLOCK:
            row[ASKED] += 1
            if a == E.CHALLENGE:
                who, role = (s[E.CUR], E.claimed_role(s[E.ACT])) if ph == E.P_CHALLENGE else (s[E.BLOCKER], s[E.BLOCK_ROLE])
                row[CHALLENGED] += 1
                row[RIGHT] += s[E.HAND + 5 * who + role] == 0
        role = role_claimed_by(a)
        if role >= 0:
            if a < E.PASS:
                c = 0 if a == E.TAX else 1 if a == E.EXCHANGE else 2 + (a - E.STEAL) // 3
            else:
                c = 4 if a == E.BLOCK_DUKE else 6 if a == E.BLOCK_CONTESSA else 5
            row[CLAIMED + c] += 1
            row[BLUFFED + c] += s[E.HAND + 5 * me + role] == 0


def summarize(row):
    """Turn one row of counts into named rates."""
    rate = lambda a, b: float(a / b) if b else float("nan")
    out = {f"actions/{k}": rate(row[ACTIONS + i], row[ACTIONS:ACTIONS + 7].sum()) for i, k in enumerate(KINDS)}
    out |= {f"bluff_rate/{c}": rate(row[BLUFFED + i], row[CLAIMED + i]) for i, c in enumerate(CLAIMS)}
    out["bluff_rate/all_claims"] = rate(row[BLUFFED:BLUFFED + 7].sum(), row[CLAIMED:CLAIMED + 7].sum())
    out["challenges/how_often"] = rate(row[CHALLENGED], row[ASKED])
    out["challenges/how_often_right"] = rate(row[RIGHT], row[CHALLENGED])
    return out
