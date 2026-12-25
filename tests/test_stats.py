import numpy as np

from coup import bots as B
from coup import engine as E
from coup import stats
from coup.env import VecCoup


def rates(kind, steps=400):
    env, out = VecCoup([2] * 200, seed=0), np.zeros((3, stats.SIZE), np.int64)
    for _ in range(steps):
        env.observe()
        a = B.act_many(env.st, env.rng, np.full(200, kind), env.mask)
        stats.tally(env.st, a, np.ones(200, bool), out)
        env.step(a)
    assert (out[1:] == 0).all(), "only two-player games were played"
    return stats.summarize(out[0])


def test_honest_bots_never_bluff_so_they_never_challenge_each_other():
    r = rates(B.HONEST)
    assert r["bluff_rate/all_claims"] == 0 and r["challenges/how_often"] == 0


def test_taxman_shows_only_tax_and_coup_with_mostly_bluffed_dukes():
    r = rates(B.TAXMAN)
    assert abs(r["actions/tax"] + r["actions/coup"] - 1) < 1e-9
    assert 0.4 < r["bluff_rate/tax"] < 0.8


def test_skeptic_challenge_rate_is_about_forty_percent():
    assert abs(rates(B.SKEPTIC)["challenges/how_often"] - 0.4) < 0.05
