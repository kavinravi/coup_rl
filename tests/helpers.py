"""Test-only helpers: build an exact position and play a scripted line."""
import numpy as np

from coup import engine as E

D, A, C, M, S = E.DUKE, E.ASSASSIN, E.CAPTAIN, E.AMBASSADOR, E.CONTESSA


class Table:
    def __init__(self, hands, coins=None, cur=0, seed=1, lost=None):
        n = len(hands)
        self.st = np.zeros(E.STATE_SIZE, np.int16)
        self.rng = np.array([seed], np.uint64)
        E.reset(self.st, self.rng, n)
        st = self.st
        deck = np.full(5, 3)
        lost = lost or [[] for _ in hands]
        st[E.HAND:E.HAND + 20] = 0
        st[E.LOST:E.LOST + 20] = 0
        for p in range(n):
            st[E.COINS + p] = coins[p] if coins else 2
            for r in hands[p]:
                st[E.HAND + 5 * p + r] += 1
                deck[r] -= 1
            for r in lost[p]:
                st[E.LOST + 5 * p + r] += 1
                deck[r] -= 1
        assert (deck >= 0).all(), "position uses more than 3 of a role"
        st[E.DECK:E.DECK + 5] = deck
        st[E.CUR] = st[E.TO_ACT] = cur

    def legal(self):
        m = np.zeros(E.N_ACTIONS, np.uint8)
        E.legal_mask(self.st, m)
        return set(np.flatnonzero(m).tolist())

    def play(self, *moves):
        for seat, a in moves:
            assert self.to_act == seat, f"expected seat {seat} to act, engine says {self.to_act}"
            assert a in self.legal(), f"{E.action_name(a)} is not legal, legal: {[E.action_name(x) for x in sorted(self.legal())]}"
            E.step(self.st, self.rng, a)
        return self

    @property
    def to_act(self): return int(self.st[E.TO_ACT])
    @property
    def phase(self): return int(self.st[E.PHASE])
    @property
    def cur(self): return int(self.st[E.CUR])
    @property
    def winner(self): return int(self.st[E.WINNER])
    @property
    def deck(self): return self.st[E.DECK:E.DECK + 5].tolist()
    def coins(self, p): return int(self.st[E.COINS + p])
    def hand(self, p): return self._cards(E.HAND, p)
    def lost(self, p): return self._cards(E.LOST, p)
    def _cards(self, base, p):
        return [r for r in range(5) for _ in range(self.st[base + 5 * p + r])]
