import torch

from coup import engine as E
from coup.env import HIDDEN_SIZE, OBS_SIZE
from coup.model import CoupNet, sample


def inputs(T=60, S=7):
    g = torch.Generator().manual_seed(0)
    obs = torch.randint(0, 3, (T, S, OBS_SIZE), dtype=torch.uint8, generator=g)
    start = torch.rand(T, S, generator=g) < 0.2
    return obs, start


def test_training_on_a_sequence_matches_playing_step_by_step():
    net = CoupNet(32)
    obs, start = inputs()
    h0 = torch.randn(7, 32)
    whole = net.sequence(obs, h0, start)
    h, steps = h0, []
    for t in range(len(obs)):
        f, h = net.step(obs[t], h, start[t])
        steps.append(f)
    assert torch.allclose(whole, torch.stack(steps), atol=1e-5)


def test_memory_is_wiped_when_a_new_game_starts():
    net = CoupNet(32)
    obs, _ = inputs()
    yes = torch.ones(7, dtype=torch.bool)
    a, _ = net.step(obs[0], torch.randn(7, 32), yes)
    b, _ = net.step(obs[0], torch.randn(7, 32), yes)
    c, _ = net.step(obs[0], torch.randn(7, 32), ~yes)
    assert torch.equal(a, b) and not torch.allclose(a, c)


def test_hidden_cards_change_the_critic_but_cannot_reach_the_policy():
    net = CoupNet(32)
    obs, start = inputs()
    feats = net.sequence(obs, net.initial(7), start)
    hidden = torch.randint(0, 3, (60, 7, HIDDEN_SIZE), dtype=torch.uint8).requires_grad_(False)
    v1, v2 = net.value_logit(feats, hidden), net.value_logit(feats, 1 + hidden)
    assert not torch.allclose(v1, v2)
    # policy and belief heads take only the features, which are built only from obs
    x = hidden.float().requires_grad_()
    policy = net.logits(feats, torch.ones(60, 7, E.N_ACTIONS, dtype=torch.bool))
    grads = torch.autograd.grad(policy.sum() + net.belief(feats).sum(), [x], allow_unused=True)
    assert grads == (None,)


def test_sampling_never_picks_an_illegal_move():
    net = CoupNet(32)
    mask = torch.rand(5000, E.N_ACTIONS) < 0.2
    mask[:, E.PASS] = True
    a, logp = sample(net.logits(torch.randn(5000, 64) * 20, mask))
    assert mask[torch.arange(5000), a].all() and torch.isfinite(logp).all()
