"""The bot's network.

Coup is a POMDP: the best move depends on what has been said and done all game, not just on
the table right now. So each seat carries a GRU memory that is updated after every public event.
"""
import torch
import torch.nn as nn
from torch.nn.utils.rnn import PackedSequence

from coup.engine import N_ACTIONS
from coup.env import HIDDEN_SIZE, OBS_SCALE, OBS_SIZE


class CoupNet(nn.Module):
    def __init__(self, hidden=256):
        super().__init__()
        self.hidden = H = hidden
        self.register_buffer("scale", torch.from_numpy(OBS_SCALE))
        self.encode = nn.Sequential(nn.Linear(OBS_SIZE, H), nn.ReLU(), nn.Linear(H, H), nn.ReLU())
        self.memory = nn.GRU(H, H)
        self.body = nn.Sequential(nn.Linear(2 * H, H), nn.ReLU())
        self.policy = nn.Linear(H, N_ACTIONS)
        # Guess of P(opponent j holds role r). Trained against the real cards as an extra task:
        # it pushes the memory to track who probably has what, and shows us what the bot believes.
        self.belief_head = nn.Linear(H, HIDDEN_SIZE)
        # The critic also sees everyone's real cards. It is only used during training, to judge moves
        # with less noise; the policy never receives this input.
        self.critic = nn.Sequential(nn.Linear(2 * H + HIDDEN_SIZE, H), nn.ReLU(), nn.Linear(H, 1))
        nn.init.orthogonal_(self.policy.weight, 0.01)
        nn.init.zeros_(self.policy.bias)

    def initial(self, streams):
        return self.scale.new_zeros(streams, self.hidden)

    def step(self, obs, h, start):
        """One event for each stream. `start` marks streams whose game has just begun."""
        z = self.encode(obs.float() * self.scale)
        h = self.memory(z[None], (h * ~start.unsqueeze(-1))[None])[1][0]
        return torch.cat([z, h], -1), h

    def sequence(self, obs, h, start):
        """The same thing over (time, stream), for training.

        Memory must be wiped mid-sequence whenever a new game starts. So cut every stream into
        single-game pieces and run them all at once as one packed batch, with no padding.
        """
        T, S = start.shape
        z = self.encode(obs.float() * self.scale)
        cut = start.clone()
        cut[0] = True
        t = torch.arange(T, device=z.device)[:, None]
        age = t - torch.where(cut, t, 0).cummax(0).values                   # moves since the piece began
        piece = (cut.T.flatten().cumsum(0) - 1).view(S, T).T                 # which piece each entry is in
        longest_first = torch.bincount(piece.flatten()).argsort(descending=True)
        rank = torch.empty_like(longest_first)
        rank[longest_first] = torch.arange(len(rank), device=z.device)
        order = (age * len(rank) + rank[piece]).flatten().argsort()          # packed layout: by age, then rank
        h0 = z.new_zeros(len(rank), self.hidden)
        h0[rank[piece[0]]] = h * ~start[0].unsqueeze(-1)
        packed = PackedSequence(z.flatten(0, 1)[order], torch.bincount(age.flatten()).cpu())
        out = self.memory(packed, h0[None])[0].data
        back = torch.empty_like(order)
        back[order] = torch.arange(T * S, device=z.device)
        return torch.cat([z, out[back].view(T, S, -1)], -1)

    def logits(self, feats, mask):
        return self.policy(self.body(feats)).masked_fill(~mask, -1e9)

    def belief(self, feats):
        return self.belief_head(self.body(feats))

    def value_logit(self, feats, hidden):
        """Logit of this seat's chance to win the game."""
        return self.critic(torch.cat([feats, hidden.float()], -1)).squeeze(-1)


def sample(logits, min_prob=0.0):
    """Draw moves. min_prob drops moves the policy itself considers very unlikely."""
    p = torch.softmax(logits, -1)
    if min_prob:
        p = torch.where(p >= min_prob, p, 0.0)
    a = torch.multinomial(p, 1)
    return a.squeeze(-1), torch.log_softmax(logits, -1).gather(-1, a).squeeze(-1)


def load_net(path, device="cpu", average=True):
    """The averaged weights are the finished bot; average=False gives the raw training weights."""
    ck = torch.load(path, map_location=device, weights_only=True)
    net = CoupNet(ck["hidden"]).to(device)
    net.load_state_dict(ck["avg" if average else "net"])
    return net.eval()
