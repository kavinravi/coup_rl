"""Train the Coup bot by self-play PPO.

    python -m coup.train --name main
    tensorboard --logdir runs

The only reward is winning: 1 for the winner, 0 for everyone else, no shaping. So the critic's
output is literally "my chance to win this game". Two details matter for a bluffing game:

- A strong entropy bonus, decayed over training. Good Coup play is random on purpose, and without
  this, self-play collapses into predictable habits and then chases itself in circles.
- Part of the games are against frozen past versions, so old weaknesses stay punished.

Optionally (guest_frac, quirky_frac) some games seat one guest with made-up habits among the bots,
like the real app will, so the bot also learns to read players who are nothing like itself.

The finished bot uses an average of the weights over roughly the last tenth of training. Self-play
tends to circle around good play instead of settling on it, and the average sits nearer the middle.
"""
import argparse
import copy
import json
import random
import time
from dataclasses import asdict, dataclass, fields
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import torch
import torch.nn.functional as F

from coup import bots as B
from coup import engine as E
from coup import habits as H
from coup import stats
from coup.env import HIDDEN_SIZE, OBS_SIZE, VecCoup
from coup.evaluate import play
from coup.model import CoupNet, load_net, sample


@dataclass
class Config:
    name: str = "main"
    out: str = "runs"
    device: str = "cuda"
    seed: int = 0
    seats: str = "2,3,4"         # table sizes, split evenly over the games
    hidden: int = 256
    envs: int = 6144             # games played in parallel
    horizon: int = 64            # moves per game between updates
    total: float = 3e9           # decisions to train for
    epochs: int = 3
    minibatches: int = 4
    lr: float = 5e-4
    lr_end: float = 5e-5
    entropy: float = 0.2
    entropy_end: float = 0.04
    clip: float = 0.2
    lam: float = 0.95
    value_coef: float = 0.5
    belief_coef: float = 0.1
    max_grad: float = 0.5
    pool_frac: float = 0.2       # share of games with one learner against frozen past versions
    guest_frac: float = 0.0      # share of games where one seat is a scripted guest with random habits
    quirky_frac: float = 0.0     # share where one seat is a frozen past version with random quirks
    pool_add: int = 50           # iterations between adding a past version
    pool_swap: int = 10          # iterations between switching which one is played
    eval_every: int = 100        # iterations
    eval_games: int = 1000
    keep_every: int = 500        # iterations between permanent checkpoints
    init: str = ""               # start from these weights
    resume: str = ""             # continue this checkpoint
    average_init: bool = True    # whether init and opponent mean the averaged weights
    gpu_share: float = 0.9       # most GPU memory to use; lower it to run several at once
    opponent: str = ""           # train only to beat this fixed checkpoint (measures how beatable it is)


def advantages(value, reward, done, last_value, lam):
    """GAE over each seat's own timeline, undiscounted. Moves by others are just part of the world."""
    adv, running, nxt = torch.zeros_like(value), torch.zeros_like(last_value), last_value
    for t in reversed(range(len(value))):
        go = (~done[t]).float()
        running = reward[t] + go * nxt - value[t] + lam * go * running
        adv[t], nxt = running, value[t]
    return adv


class Trainer:
    def __init__(self, cfg):
        self.cfg, self.dev = cfg, cfg.device
        torch.manual_seed(cfg.seed); random.seed(cfg.seed)
        self.dir = Path(cfg.out) / cfg.name
        self.dir.mkdir(parents=True, exist_ok=True)

        sizes = [int(x) for x in cfg.seats.split(",")]
        self.env = env = VecCoup([sizes[i % len(sizes)] for i in range(cfg.envs)], seed=cfg.seed)
        self.stream_env = torch.from_numpy(env.stream_env).to(self.dev)
        first = torch.from_numpy(env.first_stream).to(self.dev)
        n = torch.from_numpy(env.n_players).to(self.dev)
        k = torch.arange(E.MAX_PLAYERS, device=self.dev)
        self.streams_of = torch.where(k < n[:, None], first[:, None] + k, -1)  # game -> its streams

        # In pool games one seat learns and the rest are played by a frozen network.
        in_pool = np.arange(cfg.envs) >= cfg.envs * (1 - (1.0 if cfg.opponent else cfg.pool_frac))
        # In guest and quirky games it is the other way round: one seat is the odd one out, the rest learn.
        at = np.arange(cfg.envs) / cfg.envs
        self.has_guest = (at < cfg.guest_frac) & ~in_pool
        self.is_quirky = (at >= cfg.guest_frac) & (at < cfg.guest_frac + cfg.quirky_frac) & ~in_pool
        special = env.stream_seat == ((np.arange(cfg.envs) // len(sizes)) % env.n_players)[env.stream_env]
        self.guest = self.has_guest[env.stream_env] & special
        learner = np.where(in_pool[env.stream_env], special, ~(special & (self.has_guest | self.is_quirky)[env.stream_env]))
        self.learner = torch.from_numpy(learner).to(self.dev)
        self.frozen = torch.from_numpy(np.flatnonzero(~learner & ~self.guest)).to(self.dev)
        self.uses_frozen = in_pool | self.is_quirky
        self.habits_rng = np.random.default_rng(cfg.seed + 1)
        self.habits, self.quirks = H.roll(self.habits_rng, cfg.envs), H.roll_quirks(self.habits_rng, cfg.envs)
        self.frozen_at = torch.zeros(env.n_streams, dtype=torch.long, device=self.dev)
        self.frozen_at[self.frozen] = torch.arange(len(self.frozen), device=self.dev)

        self.net = CoupNet(cfg.hidden).to(self.dev)
        if cfg.init:
            self.net.load_state_dict(load_net(cfg.init, self.dev, cfg.average_init).state_dict())
        self.avg = copy.deepcopy(self.net).requires_grad_(False)
        self.opt = torch.optim.Adam(self.net.parameters(), lr=cfg.lr, eps=1e-5)
        self.h = self.net.initial(env.n_streams)
        self.start = torch.ones(env.n_streams, dtype=torch.bool, device=self.dev)
        self.pool, self.iteration, self.decisions = [], 0, 0
        self.set_opponent(load_net(cfg.opponent, self.dev, cfg.average_init) if cfg.opponent else self.net)

        self.counts = np.zeros((3, stats.SIZE), np.int64)
        self.learner_np = learner
        self.games, self.turns = np.zeros(3, np.int64), np.zeros(3, np.int64)
        if cfg.resume:
            self.load(cfg.resume)

    # ---- playing ----

    def set_opponent(self, net):
        """Give the frozen seats this network's weights and deal those games afresh."""
        self.opp = CoupNet(net.hidden).to(self.dev).eval().requires_grad_(False)
        self.opp.load_state_dict(net.state_dict())
        self.opp_h = self.opp.initial(len(self.frozen))
        self.env.restart(self.uses_frozen)
        self.start |= torch.from_numpy(self.uses_frozen[self.env.stream_env]).to(self.dev)

    def _gpu(self, x):
        return torch.from_numpy(x).to(self.dev)

    @torch.no_grad()
    def rollout(self):
        env, T, G, S, d = self.env, self.cfg.horizon, self.env.n_envs, self.env.n_streams, self.dev
        b = SimpleNamespace(
            h0=self.h, obs=torch.empty(T, S, OBS_SIZE, dtype=torch.uint8, device=d),
            hidden=torch.empty(T, S, HIDDEN_SIZE, dtype=torch.uint8, device=d),
            mask=torch.empty(T, G, E.N_ACTIONS, dtype=torch.bool, device=d),
            **{k: torch.empty(T, S, dtype=torch.bool, device=d) for k in ("alive", "start")},
            **{k: torch.empty(T, S, device=d) for k in ("value", "reward")},
            **{k: torch.empty(T, G, dtype=torch.long, device=d) for k in ("acting", "action")},
            logp=torch.empty(T, G, device=d), done=torch.empty(T, G, dtype=torch.bool, device=d))
        for t in range(T):
            env.observe()
            b.obs[t], b.hidden[t], b.alive[t] = self._gpu(env.obs), self._gpu(env.hidden), self._gpu(env.alive)
            b.acting[t], b.mask[t], b.start[t] = self._gpu(env.acting), self._gpu(env.mask), self.start
            feats, self.h = self.net.step(b.obs[t], self.h, self.start)
            b.value[t] = torch.sigmoid(self.net.value_logit(feats, b.hidden[t])) * b.alive[t]
            logits = self.net.logits(feats[b.acting[t]], b.mask[t])
            if len(self.frozen):
                f, self.opp_h = self.opp.step(b.obs[t][self.frozen], self.opp_h, self.start[self.frozen])
                theirs = self.opp.logits(f[self.frozen_at[b.acting[t]]], b.mask[t])
                if self.is_quirky.any():
                    theirs += self._gpu(H.tilt(env.st, self.is_quirky, self.quirks))
                logits = torch.where(self.learner[b.acting[t]][:, None], logits, theirs)
            b.action[t], b.logp[t] = sample(logits)

            a, turn = b.action[t].cpu().numpy(), env.st[:, E.TURN] + 1
            if self.has_guest.any():
                guest_turn = self.guest[env.acting]
                a = np.where(guest_turn, H.act_many(env.st, env.rng, guest_turn, env.mask, self.habits), a)
                b.action[t] = self._gpu(a)
            stats.tally(env.st, a, self.learner_np[env.acting], self.counts)
            done, won = env.step(a)
            new = np.flatnonzero(done & self.has_guest)
            self.habits[new] = H.roll(self.habits_rng, len(new))
            new = np.flatnonzero(done & self.is_quirky)
            self.quirks[new] = H.roll_quirks(self.habits_rng, len(new))
            for i in range(3):
                over = (done == 1) & (env.n_players == i + 2)
                self.games[i] += over.sum(); self.turns[i] += turn[over].sum()
            b.reward[t], b.done[t] = self._gpu(won), self._gpu(done)
            self.start = b.done[t][self.stream_env]
        env.observe()
        feats, _ = self.net.step(self._gpu(env.obs), self.h, self.start)
        last = torch.sigmoid(self.net.value_logit(feats, self._gpu(env.hidden))) * self._gpu(env.alive)
        b.adv = advantages(b.value, b.reward, b.done[:, self.stream_env], last, self.cfg.lam)
        b.ret = (b.adv + b.value).clamp(0, 1)
        self.decisions += T * G
        return b

    # ---- learning ----

    def forward(self, b, games):
        """Re-run the network over the rollout of some games."""
        s = self.streams_of[games].flatten()
        s = s[s >= 0]
        s = s[self.learner[s]]
        at = torch.zeros(self.env.n_streams, dtype=torch.long, device=self.dev)  # frozen seats: any index, weight 0
        at[s] = torch.arange(len(s), device=self.dev)
        feats = self.net.sequence(b.obs[:, s], b.h0[s], b.start[:, s])
        acting, mask = b.acting[:, games], b.mask[:, games]
        mine = feats.gather(1, at[acting][..., None].expand(-1, -1, feats.shape[-1]))
        logp = torch.log_softmax(self.net.logits(mine, mask), -1)
        return SimpleNamespace(
            streams=s, belief=self.net.belief(feats), value_logit=self.net.value_logit(feats, b.hidden[:, s]),
            logp=logp.gather(-1, b.action[:, games][..., None]).squeeze(-1),
            entropy=-(logp.exp() * logp.masked_fill(~mask, 0)).sum(-1),
            # moves by frozen opponents teach nothing, nor do moves with only one option
            weight=(self.learner[acting] & (mask.sum(-1) > 1)).float())

    def update(self, b):
        c, done = self.cfg, min(1.0, self.decisions / self.cfg.total)
        lr, ent = c.lr + (c.lr_end - c.lr) * done, c.entropy + (c.entropy_end - c.entropy) * done
        for g in self.opt.param_groups:
            g["lr"] = lr
        adv = b.adv.gather(1, b.acting)
        w = (self.learner[b.acting] & (b.mask.sum(-1) > 1)).float()
        mean = (adv * w).sum() / w.sum()
        adv = (adv - mean) / (((adv - mean) ** 2 * w).sum() / w.sum()).sqrt().clamp_min(1e-6)

        logs = {}
        for _ in range(c.epochs):
            for games in torch.randperm(self.env.n_envs, device=self.dev).chunk(c.minibatches):
                o = self.forward(b, games)
                avg = lambda x: (x * o.weight).sum() / o.weight.sum()
                diff = o.logp - b.logp[:, games]
                ratio, a = diff.exp(), adv[:, games]
                policy = avg(-torch.min(ratio * a, ratio.clamp(1 - c.clip, 1 + c.clip) * a))
                entropy = avg(o.entropy)

                live = b.alive[:, o.streams].float()
                value = (F.binary_cross_entropy_with_logits(o.value_logit, b.ret[:, o.streams], reduction="none") * live).sum() / live.sum()
                holds = (b.hidden[:, o.streams] > 0).float()
                there = holds.unflatten(-1, (3, 5)).amax(-1, keepdim=True).expand(-1, -1, -1, 5).flatten(-2) * live[..., None]
                belief = (F.binary_cross_entropy_with_logits(o.belief, holds, reduction="none") * there).sum() / there.sum()

                self.opt.zero_grad(set_to_none=True)
                (policy - ent * entropy + c.value_coef * value + c.belief_coef * belief).backward()
                norm = torch.nn.utils.clip_grad_norm_(self.net.parameters(), c.max_grad)
                self.opt.step()
                with torch.no_grad():
                    for k, v in {"policy": policy, "value": value, "belief": belief, "entropy": entropy, "grad_norm": norm,
                                 "kl": avg(diff.exp() - 1 - diff), "clipped": avg((ratio - 1).abs() > c.clip)}.items():
                        logs[k] = logs.get(k, 0) + v.detach() / (c.epochs * c.minibatches)
        with torch.no_grad():
            for p, q in zip(self.avg.parameters(), self.net.parameters()):
                p.lerp_(q, 1 / (1 + 0.1 * self.iteration))
        live = b.alive & self.learner
        logs["critic_explains"] = 1 - (b.ret - b.value)[live].var() / b.ret[live].var()
        self.iteration += 1
        return {**{k: float(v) for k, v in logs.items()}, "lr": lr, "entropy_bonus": ent}

    # ---- bookkeeping ----

    def save(self, name):
        tmp = self.dir / (name + ".tmp")
        torch.save({"net": self.net.state_dict(), "avg": self.avg.state_dict(), "opt": self.opt.state_dict(), "hidden": self.cfg.hidden,
                    "iteration": self.iteration, "decisions": self.decisions, "pool": self.pool}, tmp)
        tmp.replace(self.dir / name)

    def load(self, path):
        ck = torch.load(path, map_location=self.dev, weights_only=True)
        self.net.load_state_dict(ck["net"]); self.avg.load_state_dict(ck["avg"]); self.opt.load_state_dict(ck["opt"])
        self.iteration, self.decisions, self.pool = ck["iteration"], ck["decisions"], ck["pool"]
        if not self.cfg.opponent:
            self.set_opponent(self.net)

    def refresh_pool(self):
        c = self.cfg
        if c.opponent or not len(self.frozen):
            return
        if self.iteration % c.pool_add == 0:
            self.pool.append({k: v.cpu().clone() for k, v in self.net.state_dict().items()})
            if len(self.pool) > 40:  # thin out the middle; keep the oldest and the newest
                self.pool.pop(random.randrange(1, len(self.pool) - 5))
        if self.iteration % c.pool_swap == 0 and self.pool:
            past = CoupNet(c.hidden).to(self.dev)
            past.load_state_dict(random.choice(self.pool))
            self.set_opponent(past)

    def evaluate(self):
        """Win rates against the scripted bots and an earlier self, at every table size we train."""
        sizes = sorted({int(x) for x in self.cfg.seats.split(",")})
        me = self.net if self.cfg.opponent else self.avg
        rivals = [(f"vs_{B.NAMES[k]}", k) for k in range(len(B.NAMES))]
        if self.cfg.opponent:
            rivals = [("vs_target", self.opp)]
        elif len(self.pool) > 1:
            past = CoupNet(self.cfg.hidden).to(self.dev)
            past.load_state_dict(self.pool[len(self.pool) // 2])
            rivals.append(("vs_self_from_halfway_back", past))
        res = play([[me] + [r] * (n - 1) for _, r in rivals for n in sizes], self.cfg.eval_games,
                   seed=self.iteration, device=self.dev)
        rates = [r[0] for r in res]
        table = lambda n: f"{n - 1}_bot{'s' * (n > 2)}"
        out = {f"win_rate_{table(n)}/{name}": rates[i * len(sizes) + j]
               for i, (name, _) in enumerate(rivals) for j, n in enumerate(sizes)}
        if not self.cfg.opponent:
            # The app's setup: one odd player against a table of our bots. Lower is better for us.
            guests = [("random_habits", H.GUEST), ("quirky_self", H.Quirky(me))] + [(name, k) for k, name in enumerate(B.NAMES)]
            res = play([[me] * (n - 1) + [g] for _, g in guests for n in sizes], self.cfg.eval_games,
                       seed=self.iteration + 1, device=self.dev)
            out |= {f"guest_wins_{table(n)}/{name}": res[i * len(sizes) + j][-1]
                    for i, (name, _) in enumerate(guests) for j, n in enumerate(sizes)}
        return out

    def behaviour(self):
        out = {}
        for i in range(3):
            if self.games[i]:
                table = f"{i + 1}_bot{'s' * (i > 0)}"
                out |= {f"{k.split('/')[0]}_{table}/{k.split('/')[1]}": v for k, v in stats.summarize(self.counts[i]).items()}
                out[f"game_length/{table}"] = self.turns[i] / self.games[i]
        self.counts[:], self.games[:], self.turns[:] = 0, 0, 0
        return out

    def run(self):
        from torch.utils.tensorboard import SummaryWriter
        c = self.cfg
        writer = SummaryWriter(str(self.dir), flush_secs=10)
        writer.add_text("config", "```\n" + json.dumps(asdict(c), indent=1) + "\n```")
        (self.dir / "config.json").write_text(json.dumps(asdict(c), indent=1))
        put = lambda d: [writer.add_scalar(k, v, self.decisions) for k, v in d.items() if v == v]
        while self.decisions < c.total:
            t0 = time.time()
            self.refresh_pool()
            b = self.rollout()
            t1 = time.time()
            logs = self.update(b)
            t2 = time.time()
            if self.iteration % 10 == 0:
                put({f"training/{k}": v for k, v in logs.items()})
                put({"speed/decisions_per_second": c.horizon * c.envs / (t2 - t0), "speed/share_spent_playing": (t1 - t0) / (t2 - t0)})
            if self.iteration % c.eval_every == 0 or self.iteration == 1:
                ev = self.evaluate()
                put(ev); put(self.behaviour())
                self.save("latest.pt")
                left = (c.total - self.decisions) / (c.horizon * c.envs / (t2 - t0))
                print(f"it {self.iteration} {self.decisions / 1e6:.0f}M decisions, {c.horizon * c.envs / (t2 - t0) / 1e3:.0f}k/s, "
                      f"{left / 60:.0f} min left | ent {logs['entropy']:.2f} kl {logs['kl']:.4f} ev {logs['critic_explains']:.2f} | "
                      + " ".join(f"{k.split('/')[1][3:]}@{k[9]}={v:.2f}" for k, v in ev.items() if k.startswith("win_rate"))
                      + " | guest wins " + " ".join(f"{v:.2f}" for k, v in ev.items() if k.endswith(("random_habits", "quirky_self"))), flush=True)
            if self.iteration % c.keep_every == 0:
                self.save(f"it{self.iteration:06d}.pt")
        self.save("final.pt")
        writer.close()


def main():
    ap = argparse.ArgumentParser(formatter_class=argparse.ArgumentDefaultsHelpFormatter)
    for f in fields(Config):
        kind = (lambda s: s.lower() in ("1", "true", "yes")) if f.type is bool else f.type
        ap.add_argument("--" + f.name.replace("_", "-"), type=kind, default=f.default)
    cfg = Config(**vars(ap.parse_args()))
    torch.set_float32_matmul_precision("high")
    if cfg.device == "cuda":
        # On WSL, running out of GPU memory silently pages to RAM and crawls. Fail loudly instead.
        torch.cuda.set_per_process_memory_fraction(cfg.gpu_share)
    Trainer(cfg).run()


if __name__ == "__main__":
    main()
