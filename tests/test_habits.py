import numpy as np
import pytest

from coup import bots as B
from coup import engine as E
from coup import habits as H
from coup.env import VecCoup
from coup.evaluate import play
from coup.model import CoupNet
from helpers import A, C, D, M, S, Table


def simulate(habits, n=3, steps=300, seed=0):
    """Tables where everyone shares that game's habits. Yields (state, actions) before every move."""
    env = VecCoup([n] * len(habits), seed=seed)
    everyone = np.ones(env.n_envs, bool)
    for _ in range(steps):
        env.observe()
        a = H.act_many(env.st, env.rng, everyone, env.mask, habits)
        yield env, a
        env.step(a)


def roll(m, seed=0):
    return H.roll(np.random.default_rng(seed), m)


@pytest.mark.parametrize("n", [2, 3, 4])
def test_only_makes_legal_moves(n):
    for env, a in simulate(roll(400), n):
        assert env.mask[np.arange(env.n_envs), a].all()


def lies_and_claims(habits):
    claims = np.zeros(len(habits)); lies = np.zeros(len(habits))
    for env, a in simulate(habits):
        for e in range(env.n_envs):
            role = B.role_claimed_by(int(a[e]))
            if role >= 0:
                claims[e] += 1
                lies[e] += env.st[e, E.HAND + 5 * env.st[e, E.TO_ACT] + role] == 0
    return lies, claims


def test_a_guest_with_no_lying_habits_never_lies():
    h = roll(200)
    h[:, H.LIE:H.LIE + 4] = h[:, H.BLOCK_LIE:H.BLOCK_LIE + 3] = 0
    lies, claims = lies_and_claims(h)
    assert claims.sum() > 2000 and lies.sum() == 0


def challenge_rate(habits):
    asked = np.zeros(len(habits)); called = np.zeros(len(habits))
    for env, a in simulate(habits):
        ask = np.isin(env.st[:, E.PHASE], (E.P_CHALLENGE, E.P_CHALLENGE_BLOCK))
        asked += ask; called += ask & (a == E.CHALLENGE)
    return called / np.maximum(asked, 1)


def test_challenge_habit_runs_from_never_to_always():
    h = roll(200)
    h[:, [H.COUNTS, H.GRUDGE, H.NOTICE]] = 0
    h[:, H.CALL] = 0
    assert challenge_rate(h).max() == 0
    h[:, [H.CALL, H.NOTICE]] = 1
    assert challenge_rate(h).min() == 1


def test_a_grudge_makes_repeated_claims_more_suspect():
    h = roll(400)
    h[:, [H.COUNTS, H.CALL, H.NOTICE]] = 0
    h[:, H.GRUDGE] = 0.3
    asked = np.zeros(20); called = np.zeros(20)
    for env, a in simulate(h):
        s = env.st[env.st[:, E.PHASE] == E.P_CHALLENGE]; x = a[env.st[:, E.PHASE] == E.P_CHALLENGE]
        for row, move in zip(s, x):
            k = min(19, row[E.CLAIMS + 5 * row[E.CUR] + E.claimed_role(row[E.ACT])])
            asked[k] += 1; called[k] += move == E.CHALLENGE
    assert called[1] == 0 and asked[1] > 500
    assert 0.2 < called[2] / asked[2] < 0.4 < called[3] / asked[3]


def test_guests_only_use_what_their_seat_can_see():
    """Swap everybody else's hidden cards with the deck: the move must not change."""
    habits, gen, checked = roll(300), np.random.default_rng(1), 0
    for env, a in simulate(habits, steps=80):
        st = env.st.copy()
        for e in range(env.n_envs):
            me, n = st[e, E.TO_ACT], st[e, E.N]
            others = [p for p in range(n) if p != me]
            pile = np.repeat(np.arange(5), st[e, E.DECK:E.DECK + 5] + sum(st[e, E.HAND + 5 * p:E.HAND + 5 * p + 5] for p in others))
            gen.shuffle(pile)
            for p in others:
                k = E.influence(st[e], p)
                st[e, E.HAND + 5 * p:E.HAND + 5 * p + 5] = np.bincount(pile[:k], minlength=5); pile = pile[k:]
            st[e, E.DECK:E.DECK + 5] = np.bincount(pile, minlength=5)
            checked += 1
        rng = env.rng.copy()
        x = H.act_many(env.st, rng.copy(), np.ones(env.n_envs, bool), env.mask, habits)
        y = H.act_many(st, rng.copy(), np.ones(env.n_envs, bool), env.mask, habits)
        assert (x == y).all()
    assert checked > 10000


def test_rolled_guests_differ_a_lot():
    h = roll(400)
    lies, claims = lies_and_claims(h)
    rate = (lies / np.maximum(claims, 1))[claims > 20]
    assert (rate < 0.05).mean() > 0.1 and (rate > 0.5).mean() > 0.1
    calls = challenge_rate(h)
    assert (calls < 0.03).mean() > 0.1 and (calls > 0.4).mean() > 0.05


def test_games_without_a_guest_are_left_alone():
    env = VecCoup([2] * 10, seed=0); env.observe()
    who = np.arange(10) % 2 == 0
    before = env.rng.copy()
    a = H.act_many(env.st, env.rng, who, env.mask, roll(10))
    assert (a[~who] == 0).all() and (env.rng[~who] == before[~who]).all() and (env.rng[who] != before[who]).all()


def test_guests_can_sit_in_matches():
    r = play([[B.RANDOM, H.GUEST], [B.HONEST, B.HONEST, H.GUEST]], games=2000, device="cpu")
    assert r[0][1] > 0.55, "a guest should beat random play"
    assert 0.95 < sum(r[1]) <= 1.0001 and r[1][2] > 0.05  # honest tables sometimes hit the turn limit


def quirks(**kw):
    q = np.zeros((1, H.QUIRKS), np.float32)
    for k, v in kw.items():
        q[0, getattr(H, k)] = v
    return q


def tilt(t, q):
    return H.tilt(t.st[None], np.ones(1, bool), q)[0]


def test_a_lying_quirk_only_pushes_moves_that_are_lies():
    t = Table([[D, S], [C, C]], coins=[3, 2])
    x = tilt(t, quirks(Q_LIE=2))
    assert {a for a in t.legal() if x[a]} == {E.EXCHANGE, E.STEAL, E.ASSASSINATE} and x[E.STEAL] == 2
    t.play((0, E.FOREIGN_AID))
    assert tilt(t, quirks(Q_LIE=2))[E.BLOCK_DUKE] == 2, "seat 1 has no Duke, so this block is a lie"


def test_a_calling_quirk_pushes_challenges_and_nothing_else():
    t = Table([[D, S], [C, C]]).play((0, E.TAX))
    x = tilt(t, quirks(Q_CALL=-3))
    assert x[E.CHALLENGE] == -3 and np.abs(x).sum() == 3


def test_unmarked_games_are_not_tilted():
    st = np.stack([Table([[D, S], [C, C]]).st] * 2)
    x = H.tilt(st, np.array([True, False]), H.roll_quirks(np.random.default_rng(0), 2))
    assert (x[0] != 0).any() and (x[1] == 0).all()


def test_quirky_networks_can_sit_in_matches():
    net = CoupNet(16)  # untrained, so close to uniformly random
    r = play([[net, H.Quirky(net)], [net, net, H.Quirky(net)]], games=300, device="cpu")
    assert all(sum(x) > 0.9 and min(x) > 0.1 for x in r)
