"""Export the bots for the website, and the answers its TypeScript port has to reproduce.

    python -m coup.export --solo runs/main/final.pt --table runs/guests/final.pt

Writes web/models/{solo,table}.{bin,json} (policy weights only) and web/tests/fixtures/*.json.
"""
import argparse
import json
from pathlib import Path

import numpy as np
import torch

from coup import engine as E
from coup import habits as H
from coup.env import OBS_SCALE, VecCoup
from coup.model import load_net

WEB = Path(__file__).parent.parent / "web"
# Everything needed to choose a move. The critic and the belief head stay behind.
LAYERS = ["encode.0", "encode.2", "memory", "body.0", "policy"]


def export_net(net, name, folder):
    tensors, blob, at = {}, [], 0
    for k, v in net.state_dict().items():
        if any(k.startswith(layer + ".") for layer in LAYERS):
            x = v.cpu().numpy().astype("<f4")
            tensors[k] = {"at": at, "shape": list(x.shape)}
            blob.append(x.tobytes()); at += x.size
    folder.mkdir(parents=True, exist_ok=True)
    (folder / f"{name}.bin").write_bytes(b"".join(blob))
    (folder / f"{name}.json").write_text(json.dumps({"hidden": net.hidden, "scale": [round(float(s), 9) for s in OBS_SCALE], "tensors": tensors}))


def fnv(*arrays):
    """FNV-1a over small integers, so whole positions compare as one number."""
    h = 2166136261
    for x in arrays:
        for v in np.asarray(x).ravel().tolist():
            h = ((h ^ (int(v) & 0xFFFF)) * 16777619) & 0xFFFFFFFF
    return h


def rule_games(n, games, seed):
    """Play random-habit guests and record each move with a hash of everything that follows it."""
    env = VecCoup([n] * games, seed=seed, auto_reset=False)
    rng0 = np.random.default_rng(seed + 1).integers(0, 2**63, (games, 1)).astype(np.uint64)
    env.rng[:] = rng0
    env.restart(np.ones(games, bool))
    habits = H.roll(np.random.default_rng(seed), env.n_streams)
    chooser = np.random.default_rng(seed + 2)
    own_rng = env.rng.copy()  # the players' own dice, kept apart from the deck's
    out = [{"n": n, "seed": str(int(rng0[e, 0])), "moves": [], "hashes": []} for e in range(games)]
    while True:
        env.observe()
        obs = env.obs.reshape(games, n, -1)
        live = env.st[:, E.PHASE] != E.P_OVER
        for e in range(games):
            if len(out[e]["hashes"]) == len(out[e]["moves"]):
                out[e]["hashes"].append(fnv(env.st[e], env.mask[e] if live[e] else [], obs[e]))
        if not live.any():
            return out
        a = H.act_many(env.st, own_rng, np.ones(games, bool), env.mask, habits[env.acting])
        for e in np.flatnonzero(live):
            if chooser.random() < 0.25:  # guests never do some things, so mix in any legal move
                a[e] = chooser.choice(np.flatnonzero(env.mask[e]))
            out[e]["moves"].append(int(a[e]))
        env.step(a)


@torch.no_grad()
def net_games(net, n, games, seed):
    """Let the bot play itself and record what it thinks of every move."""
    env = VecCoup([n] * games, seed=seed, auto_reset=False)
    rng0 = np.random.default_rng(seed + 1).integers(0, 2**63, (games, 1)).astype(np.uint64)
    env.rng[:] = rng0
    env.restart(np.ones(games, bool))
    torch.manual_seed(seed)
    h, start = net.initial(env.n_streams), torch.ones(env.n_streams, dtype=torch.bool)
    out = [{"n": n, "seed": str(int(rng0[e, 0])), "moves": [], "probs": []} for e in range(games)]
    while (env.st[:, E.PHASE] != E.P_OVER).any():
        env.observe()
        feats, h = net.step(torch.from_numpy(env.obs), h, start)
        start[:] = False
        mask = torch.from_numpy(env.mask).bool()
        live = env.st[:, E.PHASE] != E.P_OVER
        mask[~torch.from_numpy(live), 0] = True
        p = torch.softmax(net.logits(feats[torch.from_numpy(env.acting)], mask), -1)
        a = torch.multinomial(p, 1)[:, 0].numpy()
        for e in np.flatnonzero(live):
            out[e]["moves"].append(int(a[e]))
            out[e]["probs"].append({int(k): round(float(p[e, k]), 5) for k in np.flatnonzero(env.mask[e])})
        env.step(a)
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--solo", default="runs/main/final.pt", help="the bot for 2 player tables")
    ap.add_argument("--table", default="runs/guests/final.pt", help="the bot for 3 and 4 player tables")
    ap.add_argument("--games", type=int, default=40, help="rule games per table size")
    ap.add_argument("--fixtures", default=str(WEB / "tests" / "fixtures"))
    a = ap.parse_args()
    nets = {"solo": load_net(a.solo), "table": load_net(a.table)}
    for name, net in nets.items():
        export_net(net, name, WEB / "models")
    out = Path(a.fixtures); out.mkdir(parents=True, exist_ok=True)
    rules = [g for n in (2, 3, 4) for g in rule_games(n, a.games, 100 + n)]
    (out / "rules.json").write_text(json.dumps(rules, separators=(",", ":")))
    bots = {"solo": net_games(nets["solo"], 2, 6, 1), "table": net_games(nets["table"], 3, 4, 2) + net_games(nets["table"], 4, 4, 3)}
    (out / "bots.json").write_text(json.dumps(bots, separators=(",", ":")))
    print(f"{len(rules)} rule games, {sum(len(g['moves']) for g in rules)} moves")


if __name__ == "__main__":
    main()
