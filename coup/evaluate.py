"""Play matches between networks and scripted bots.

    python -m coup.evaluate runs/main/latest.pt --games 5000
"""
import argparse

import numpy as np
import torch

from coup import bots as B
from coup import engine as E
from coup import habits as H
from coup.env import VecCoup
from coup.model import CoupNet, load_net, sample


@torch.no_grad()
def play(matchups, games=1000, seed=0, device="cuda", min_prob=0.0):
    """Each matchup is a list of 2-4 players: a CoupNet, a bot id, or one of the guests in
    coup/habits.py (GUEST or Quirky(net)), who get new habits for every game. Every game is played to the end.

    Returns, for each matchup, the win rate of each listed player. Seats are shuffled per game.
    """
    rng = np.random.default_rng(seed)
    env = VecCoup([len(m) for m in matchups for _ in range(games)], seed=seed, auto_reset=False)
    slot = np.concatenate([rng.permutation(len(m)) for m in matchups for _ in range(games)])  # stream -> player
    match = env.stream_env // games
    kind = np.array([p if isinstance(p := matchups[m][s], (int, np.integer)) else -1 for m, s in zip(match, slot)])

    guest, habits = kind == H.GUEST, H.roll(rng, env.n_streams)
    kind[guest] = -1

    quirks = H.roll_quirks(rng, env.n_streams)
    nets = {id(p): p for m in matchups for p in m if isinstance(p, (CoupNet, H.Quirky))}
    seats, where = [], np.full(env.n_streams, -1)
    quirky = np.zeros(env.n_streams, bool)
    for p in nets.values():
        idx = np.flatnonzero([matchups[m][s] is p for m, s in zip(match, slot)])
        where[idx] = np.arange(len(idx))
        quirky[idx] = isinstance(p, H.Quirky)
        net = p.net if isinstance(p, H.Quirky) else p
        seats.append([net, idx, net.initial(len(idx)), torch.ones(len(idx), dtype=torch.bool, device=device)])
    owner = np.full(env.n_streams, -1)
    for i, s in enumerate(seats):
        owner[s[1]] = i

    wins = np.zeros(env.n_streams)
    while (env.st[:, E.PHASE] != E.P_OVER).any():
        env.observe()
        actions = B.act_many(env.st, env.rng, kind[env.acting], env.mask)
        actions += H.act_many(env.st, env.rng, guest[env.acting], env.mask, habits[env.acting])
        live = env.st[:, E.PHASE] != E.P_OVER
        for i, s in enumerate(seats):
            net, idx, h, start = s
            feats, s[2] = net.step(torch.from_numpy(env.obs[idx]).to(device), h, start)
            start[:] = False
            g = np.flatnonzero(live & (owner[env.acting] == i))
            if len(g):
                f = feats[torch.from_numpy(where[env.acting[g]]).to(device)]
                logits = net.logits(f, torch.from_numpy(env.mask[g]).to(device).bool())
                if quirky[idx[0]]:
                    logits += torch.from_numpy(H.tilt(env.st[g], quirky[env.acting[g]], quirks[env.acting[g]])).to(device)
                a, _ = sample(logits, min_prob)
                actions[g] = a.cpu().numpy()
        wins += env.step(actions)[1]
    return [[float(wins[(match == m) & (slot == p)].sum() / games) for p in range(len(matchups[m]))]
            for m in range(len(matchups))]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("nets", nargs="+", help="checkpoint, optionally followed by others to play against")
    ap.add_argument("--games", type=int, default=4000)
    ap.add_argument("--min-prob", type=float, default=0.0)
    ap.add_argument("--device", default="cuda")
    a = ap.parse_args()
    me, *others = [load_net(p, a.device) for p in a.nets]
    rivals = [(name, kind) for kind, name in enumerate(B.NAMES)] + list(zip(a.nets[1:], others))
    matchups = [[me] + [r] * (n - 1) for _, r in rivals for n in (2, 3, 4)]
    rates = [r[0] for r in play(matchups, a.games, device=a.device, min_prob=a.min_prob)]
    print(f"{'win rate against':<32}{'1 bot':>8}{'2 bots':>8}{'3 bots':>8}\n{'(an even match)':<32}{0.5:8.3f}{1/3:8.3f}{0.25:8.3f}")
    for i, (name, _) in enumerate(rivals):
        print(f"{name[-30:]:<32}" + "".join(f"{x:8.3f}" for x in rates[3 * i:3 * i + 3]))


if __name__ == "__main__":
    main()
