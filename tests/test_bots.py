import numpy as np
import pytest

from coup import bots as B
from coup import engine as E
from coup import env as V
from helpers import A, C, D, M, S, Table


def act(t, kind, seed=0):
    m = np.zeros(E.N_ACTIONS, np.uint8)
    E.legal_mask(t.st, m)
    return B.act(t.st, np.array([seed], np.uint64), kind, m)


def match(kinds, games=2000, seed=0):
    """Win rate of each seat's bot over many games."""
    n = len(kinds)
    env = V.VecCoup([n] * games, seed=seed, auto_reset=False)
    wins = np.zeros(env.n_streams)
    who = np.tile(np.array(kinds), games)
    while (env.st[:, E.PHASE] != E.P_OVER).any():
        env.observe()
        wins += env.step(B.act_many(env.st, env.rng, who[env.acting], env.mask))[1]
    return wins.reshape(games, n).mean(0)


@pytest.mark.parametrize("kind", range(len(B.NAMES)))
@pytest.mark.parametrize("n", [2, 4])
def test_bots_only_make_legal_moves(kind, n):
    env = V.VecCoup([n] * 200, seed=kind)
    for _ in range(300):
        env.observe()
        a = B.act_many(env.st, env.rng, np.full(env.n_envs, kind), env.mask)
        assert env.mask[np.arange(env.n_envs), a].all()
        env.step(a)


def test_honest_bot_never_claims_a_role_it_lacks():
    env = V.VecCoup([3] * 300, seed=5)
    claims = 0
    for _ in range(300):
        env.observe()
        a = B.act_many(env.st, env.rng, np.full(env.n_envs, B.HONEST), env.mask)
        for e in range(env.n_envs):
            role = B.role_claimed_by(int(a[e]))
            if role >= 0:
                claims += 1
                assert env.st[e, E.HAND + 5 * env.st[e, E.TO_ACT] + role] > 0
        env.step(a)
    assert claims > 1000


@pytest.mark.parametrize("kind", [B.HONEST, B.SOLID])
def test_impossible_claims_are_challenged(kind):
    t = Table([[A, C], [D, D]], lost=[[], []])
    t.st[E.DECK + D] -= 1
    t.st[E.LOST + 5 * 0 + D] += 1
    t.play((0, E.TAX))
    assert act(t, kind) == E.CHALLENGE


def test_solid_bot_on_its_last_card_always_fights_an_assassination():
    for seed in range(50):
        t = Table([[A, D], [D], [M, M]], coins=[3, 2, 2], lost=[[], [C], []])
        t.play((0, E.ASSASSINATE), (1, E.PASS), (2, E.PASS))
        assert act(t, B.SOLID, seed) == E.BLOCK_CONTESSA


def test_bots_finish_off_the_biggest_threat():
    t = Table([[D, C], [A], [M, M]], coins=[8, 1, 6], lost=[[], [S], []])
    assert act(t, B.HONEST) == E.COUP + 1


def test_skill_ordering_against_random():
    assert match([B.HONEST, B.RANDOM])[0] > 0.8
    # random challenges half of all claims, which punishes solid's bluffs, so expect less here
    assert match([B.SOLID, B.RANDOM])[0] > 0.7
