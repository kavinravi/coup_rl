import numpy as np
import torch

from coup import bots as B
from coup import engine as E
from coup import habits as H
from coup.evaluate import play
from coup.model import CoupNet, load_net
from coup.train import Config, Trainer, advantages
from helpers import A, C, D, M, S, Table


def test_advantages_with_full_lookahead_are_outcome_minus_estimate():
    v = torch.tensor([[0.5], [0.6], [0.3], [0.8]])
    r = torch.tensor([[0.0], [1.0], [0.0], [0.0]])
    done = torch.tensor([[False], [True], [False], [False]])
    adv = advantages(v, r, done, last_value=torch.tensor([0.9]), lam=1.0)
    assert torch.allclose(adv.squeeze(), torch.tensor([0.5, 0.4, 0.6, 0.1]))


def test_advantages_with_no_lookahead_use_the_next_estimate():
    v = torch.tensor([[0.5], [0.6], [0.3]])
    r = torch.tensor([[0.0], [1.0], [0.0]])
    done = torch.tensor([[False], [True], [False]])
    adv = advantages(v, r, done, last_value=torch.tensor([0.9]), lam=0.0)
    assert torch.allclose(adv.squeeze(), torch.tensor([0.1, 0.4, 0.6]))


def tiny(tmp_path, **kw):
    base = dict(name="t", out=str(tmp_path), envs=60, horizon=16, minibatches=2, hidden=32, device="cpu", total=1e9)
    return Trainer(Config(**{**base, **kw}))


def test_rollout_credits_the_winner_and_only_the_winner(tmp_path):
    t = tiny(tmp_path, horizon=200)
    b = t.rollout()
    per_env = torch.zeros(200, t.env.n_envs).index_add_(1, t.stream_env, b.reward)
    assert b.done.sum() > 50
    assert (per_env[b.done] <= 1).all() and (per_env[~b.done] == 0).all()
    assert per_env.sum() / b.done.sum() > 0.95


def test_eliminated_players_have_zero_value(tmp_path):
    t = tiny(tmp_path, horizon=100)
    b = t.rollout()
    assert (~b.alive).any() and (b.value[~b.alive] == 0).all()


def test_memory_restarts_exactly_when_a_game_does(tmp_path):
    t = tiny(tmp_path, horizon=100)
    b = t.rollout()
    assert b.start[0].all()
    assert (b.start[1:] == b.done[:-1][:, t.stream_env]).all()


def test_stored_probabilities_match_the_network_that_played(tmp_path):
    """If this drifts, PPO ratios are wrong from the first update."""
    t = tiny(tmp_path, pool_frac=0.0)
    for _ in range(2):  # the second rollout starts mid-game with live memory
        b = t.rollout()
    out = t.forward(b, torch.arange(t.env.n_envs))
    assert torch.allclose(out.logp, b.logp, atol=1e-4)
    alive = b.alive[:, out.streams]
    assert torch.allclose(torch.sigmoid(out.value_logit)[alive], b.value[:, out.streams][alive], atol=1e-4)


def test_frozen_opponents_play_their_own_policy_and_are_not_trained_on(tmp_path):
    t = tiny(tmp_path, pool_frac=0.5)
    always_first = CoupNet(32)
    with torch.no_grad():  # an opponent whose only wish is Income, else Pass
        always_first.policy.weight.zero_(); always_first.policy.bias.zero_()
        always_first.policy.bias[E.INCOME] = always_first.policy.bias[E.PASS] = 100
    t.set_opponent(always_first)
    b = t.rollout()
    frozen_turn = ~t.learner[b.acting]
    ok = b.mask[..., E.INCOME] | b.mask[..., E.PASS]
    a = b.action[frozen_turn & ok]
    assert len(a) > 50 and torch.isin(a, torch.tensor([E.INCOME, E.PASS])).all()
    assert not (t.forward(b, torch.arange(t.env.n_envs)).weight.bool() & frozen_turn).any()


def test_a_checkpoint_resumes_where_it_stopped(tmp_path):
    t = tiny(tmp_path)
    t.update(t.rollout())
    t.save("x.pt")
    u = tiny(tmp_path, resume=str(t.dir / "x.pt"))
    assert u.decisions == t.decisions > 0
    assert all(torch.equal(p, q) for p, q in zip(t.net.state_dict().values(), u.net.state_dict().values()))


def test_match_results_are_win_rates_per_player():
    r = play([[B.HONEST, B.RANDOM], [B.RANDOM] * 4], games=1000, device="cpu")
    assert r[0][0] > 0.8 and abs(sum(r[0]) - 1) < 0.02
    assert all(abs(x - 0.25) < 0.06 for x in r[1])


def test_attack_mode_trains_one_seat_per_game_against_the_fixed_target(tmp_path):
    t = tiny(tmp_path, seats="2,3,4")
    t.save("target.pt")
    path = str(t.dir / "target.pt")
    a = tiny(tmp_path, name="attack", seats="2,3,4", opponent=path, init=path, pool_swap=1, pool_add=1)
    seats = torch.zeros(a.env.n_envs, dtype=torch.long).index_add_(0, a.stream_env, a.learner.long())
    assert (seats == 1).all()
    before = {k: v.clone() for k, v in a.opp.state_dict().items()}
    for _ in range(3):
        a.refresh_pool()
        a.update(a.rollout())
    assert all(torch.equal(v, before[k]) for k, v in a.opp.state_dict().items()), "the target must never change"
    assert any(not torch.equal(v, before[k]) for k, v in a.net.state_dict().items()), "the attacker must learn"
    assert set(a.evaluate()) == {"win_rate_1_bot/vs_target", "win_rate_2_bots/vs_target", "win_rate_3_bots/vs_target"}


def test_average_weights_trail_the_live_ones_and_are_what_gets_loaded(tmp_path):
    t = tiny(tmp_path)
    for _ in range(3):
        t.update(t.rollout())
    t.save("x.pt")
    live, avg = load_net(t.dir / "x.pt", average=False), load_net(t.dir / "x.pt")
    w = lambda net: net.policy.weight
    assert torch.equal(w(live), w(t.net)) and torch.equal(w(avg), w(t.avg))
    assert not torch.equal(w(live), w(avg))


def test_guest_games_have_one_guest_and_the_rest_learn(tmp_path):
    t = tiny(tmp_path, guest_frac=0.5, quirky_frac=0.0, pool_frac=0.2, horizon=120)
    guests = torch.zeros(t.env.n_envs, dtype=torch.long).index_add_(0, t.stream_env, (~t.learner).long())
    assert (guests[:30] == 1).all() and (guests[30:48] == 0).all()
    assert sorted(set(t.env.n_players[:30])) == [2, 3, 4]
    t.habits[:, H.CALL] = t.habits[:, H.NOTICE] = 1; t.habits[:, H.COUNTS] = 0
    first = t.habits.copy()
    b = t.rollout()
    guest_turn = torch.zeros_like(b.acting, dtype=torch.bool)
    guest_turn[:, :30] = ~t.learner[b.acting[:, :30]]
    first_game = b.done.long().cumsum(0) - b.done.long() == 0
    asked = guest_turn & first_game & b.mask[..., E.CHALLENGE]
    assert asked.sum() > 20 and (b.action[asked] == E.CHALLENGE).all(), "the guest must play by its habits, not the network"
    out = t.forward(b, torch.arange(t.env.n_envs))
    assert not (out.weight.bool() & guest_turn).any(), "nothing is learned from the guest's own moves"
    over = b.done.any(0).numpy()[:30]
    changed = (t.habits[:30] != first[:30]).any(1)
    assert over.any() and (changed == over).all(), "habits last exactly one game"


def test_probabilities_still_match_with_guests_at_the_table(tmp_path):
    t = tiny(tmp_path, pool_frac=0.0, guest_frac=0.3, quirky_frac=0.3)
    for _ in range(2):
        b = t.rollout()
    out = t.forward(b, torch.arange(t.env.n_envs))
    mine = t.learner[b.acting]
    assert torch.allclose(out.logp[mine], b.logp[mine], atol=1e-4)


def test_quirky_games_seat_one_tilted_copy_of_the_frozen_network(tmp_path):
    t = tiny(tmp_path, guest_frac=0.2, quirky_frac=0.5, pool_frac=0.0, horizon=60)
    outsiders = torch.zeros(t.env.n_envs, dtype=torch.long).index_add_(0, t.stream_env, (~t.learner).long())
    assert outsiders.tolist() == [1] * 42 + [0] * 18
    assert len(t.frozen) == 30, "only the quirky seats are played by the frozen network"
    t.quirks[:] = 0; t.quirks[:, H.Q_CALL] = 100
    t.set_opponent(t.net)
    before = t.quirks.copy()
    b = t.rollout()
    theirs = torch.zeros_like(b.acting, dtype=torch.bool)
    theirs[:, 12:42] = ~t.learner[b.acting[:, 12:42]]
    first_game = b.done.long().cumsum(0) - b.done.long() == 0
    asked = theirs & first_game & b.mask[..., E.CHALLENGE]
    assert asked.sum() > 20 and (b.action[asked] == E.CHALLENGE).all()
    others = ~theirs & b.mask[..., E.CHALLENGE]
    others[:, :12] = False
    assert 0.3 < (b.action[others] == E.CHALLENGE).float().mean() < 0.7, "nobody else is tilted"
    assert not (t.forward(b, torch.arange(t.env.n_envs)).weight.bool() & theirs).any()
    changed = (t.quirks[12:42] != before[12:42]).any(1)
    assert (changed == b.done.any(0).numpy()[12:42]).all() and changed.any()


def test_evaluation_reports_how_often_one_guest_beats_the_bots(tmp_path):
    t = tiny(tmp_path, eval_games=50)
    r = t.evaluate()
    for table in ("1_bot", "2_bots", "3_bots"):
        assert 0 <= r[f"guest_wins_{table}/random_habits"] <= 1 and f"guest_wins_{table}/taxman" in r
