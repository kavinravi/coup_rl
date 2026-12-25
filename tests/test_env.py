"""What each player can see, and the parallel environment."""
import numpy as np
import pytest

from coup import engine as E
from coup import env as V
from helpers import A, C, D, M, S, Table


def obs(st, seat):
    out = np.zeros(V.OBS_SIZE, np.uint8)
    V.encode(st, seat, out)
    return out


def random_states(n, games=150, seed=0):
    """Every position met in some random games."""
    pick, m = np.random.default_rng(seed), np.zeros(E.N_ACTIONS, np.uint8)
    for g in range(games):
        st, rng = np.zeros(E.STATE_SIZE, np.int16), np.array([g], np.uint64)
        E.reset(st, rng, n)
        while st[E.PHASE] != E.P_OVER:
            yield st, pick
            E.legal_mask(st, m)
            E.step(st, rng, int(pick.choice(np.flatnonzero(m))))


@pytest.mark.parametrize("n", [2, 3, 4])
def test_observation_never_depends_on_hidden_cards(n):
    """Redeal everything this seat cannot see. The observation must not change."""
    changed = 0
    for st, pick in random_states(n):
        seat = int(pick.integers(n))
        other = st.copy()
        hands = other[E.HAND:E.HAND + 20].reshape(4, 5)
        deck = other[E.DECK:E.DECK + 5]
        pool = np.repeat(np.tile(np.arange(5), 1), deck + hands.sum(0) - hands[seat])
        pick.shuffle(pool)
        at = 0
        for p in range(n):
            if p == seat: continue
            k = int(hands[p].sum())
            hands[p] = np.bincount(pool[at:at + k], minlength=5)
            at += k
        deck[:] = np.bincount(pool[at:], minlength=5)
        # which card an opponent put back during an exchange is hidden too
        if st[E.TO_ACT] != seat:
            other[E.FIRST_RETURN] = pick.integers(5)
        changed += (other != st).any()
        assert (obs(st, seat) == obs(other, seat)).all()
    assert changed > 1000, "the test must actually have changed hidden cards"


def test_returned_exchange_card_is_not_announced():
    seen = []
    for keep in (0, 1):
        t = Table([[M, D], [A, S]]).play((0, E.EXCHANGE), (1, E.PASS))
        t.play((0, sorted(t.legal())[keep]))
        seen.append(obs(t.st, 1))
    assert (seen[0] == seen[1]).all()


@pytest.mark.parametrize("line", [
    [(0, E.COUP)],                                          # couped
    [(0, E.INCOME), (1, E.TAX), (0, E.CHALLENGE)],          # caught bluffing
    [(0, E.TAX), (1, E.CHALLENGE)],                         # challenged and was wrong
])
def test_nobody_can_tell_that_a_player_losing_a_card_holds_a_pair(line):
    """Skipping the "which card?" question for a pair would give the second card away."""
    views = [obs(Table([[D, C], hand], coins=[7, 2]).play(*line).st, 0) for hand in ([A, A], [A, S])]
    assert (views[0] == views[1]).all()


def test_own_hand_is_visible():
    a = Table([[D, C], [A, S]]).st
    b = Table([[D, M], [A, S]]).st
    assert (obs(a, 0) != obs(b, 0)).any()


@pytest.mark.parametrize("n", [2, 3, 4])
def test_observation_does_not_depend_on_seat_number(n):
    """Moving everyone one seat along must look identical from the moved seat."""
    for st, _ in random_states(n, games=40):
        r = st.copy()
        for base, w in ((E.COINS, 1), (E.HAND, 5), (E.LOST, 5), (E.CLAIMS, 5)):
            block = st[base:base + n * w].reshape(n, w)
            r[base:base + n * w] = np.roll(block, 1, axis=0).ravel()
        for f in (E.CUR, E.TO_ACT, E.TARGET, E.BLOCKER, E.EV_ACTOR):
            if st[f] >= 0:
                r[f] = (st[f] + 1) % n
        for p in range(n):
            assert (obs(st, p) == obs(r, (p + 1) % n)).all()


def test_opponents_hidden_cards_reach_only_the_critic_input():
    t = Table([[D, C], [A, S], [M, M]])
    out = np.zeros(V.HIDDEN_SIZE, np.uint8)
    V.encode_hidden(t.st, 1, out)
    assert out.reshape(3, 5).tolist() == [[0, 0, 0, 2, 0], [1, 0, 1, 0, 0], [0] * 5]


# ---- parallel environment ----

def play_random(env, steps, seed=0):
    pick = np.random.default_rng(seed)
    for _ in range(steps):
        env.observe()
        noise = pick.random(env.mask.shape) * env.mask
        yield env.step(noise.argmax(1).astype(np.int64))


def test_streams_cover_every_seat_of_every_game():
    env = V.VecCoup([2, 4, 3], seed=0)
    assert env.stream_env.tolist() == [0, 0, 1, 1, 1, 1, 2, 2, 2]
    assert env.stream_seat.tolist() == [0, 1, 0, 1, 2, 3, 0, 1, 2]


def test_observe_matches_the_single_game_encoder():
    env = V.VecCoup([2, 3, 4] * 5, seed=3)
    for _ in play_random(env, 60):
        env.observe()
        for s in range(env.n_streams):
            e, p = env.stream_env[s], env.stream_seat[s]
            assert (env.obs[s] == obs(env.st[e], p)).all()
            assert env.alive[s] == (E.influence(env.st[e], p) > 0)
        for e in range(env.n_envs):
            s = env.acting[e]
            assert (env.stream_env[s], env.stream_seat[s]) == (e, env.st[e, E.TO_ACT])


def test_finished_games_report_one_winner_and_restart():
    env = V.VecCoup([2, 3, 4] * 20, seed=1)
    games = 0
    for done, won in play_random(env, 400):
        winners = np.bincount(env.stream_env, weights=won, minlength=env.n_envs)
        assert (winners <= done).all() and (winners[done == 0] == 0).all()
        assert (env.st[:, E.PHASE] != E.P_OVER).all()
        assert (env.st[done == 1, E.TURN] == 0).all()
        games += winners.sum()
    assert games > 200


def test_without_restart_finished_games_stay_finished():
    env = V.VecCoup([2] * 30, seed=1, auto_reset=False)
    total = np.zeros(env.n_streams)
    for _, won in play_random(env, 2000):
        total += won
    assert (env.st[:, E.PHASE] == E.P_OVER).all()
    assert total.sum() == 30, "each game's win is reported exactly once"


def test_batch_games_also_ask_which_card_to_lose_when_both_match():
    """The same rule as in test_engine, but through the compiled batch code that training really uses."""
    env = V.VecCoup([2] * 4, seed=1, auto_reset=False)
    t = Table([[D, A], [C, C]], coins=[7, 2])
    env.st[:] = t.st
    env.step(np.full(4, E.COUP))
    assert (env.st[:, E.PHASE] == E.P_LOSE).all() and (env.st[:, E.TO_ACT] == 1).all()


def test_batch_and_single_games_follow_the_same_rules():
    env = V.VecCoup([4] * 200, seed=3, auto_reset=False)
    st, rng, pick = env.st.copy(), env.rng.copy(), np.random.default_rng(0)
    for _ in range(150):
        env.observe()
        a = np.array([pick.choice(np.flatnonzero(m)) if m.any() else 0 for m in env.mask])
        for e in np.flatnonzero(st[:, E.PHASE] != E.P_OVER):
            E.step(st[e], rng[e], a[e])
        env.step(a)
        assert (st == env.st).all()
