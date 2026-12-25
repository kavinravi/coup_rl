"""One test per rule in RULES.md."""
import numpy as np
import pytest

from coup import engine as E
from helpers import A, C, D, M, S, Table

PASS, CH = E.PASS, E.CHALLENGE
INCOME, AID, TAX, EXCH = E.INCOME, E.FOREIGN_AID, E.TAX, E.EXCHANGE
steal, assassinate, coup = (lambda k: E.STEAL + k - 1), (lambda k: E.ASSASSINATE + k - 1), (lambda k: E.COUP + k - 1)
card = lambda r: E.CARD + r


def new_game(n, seed=0):
    st, rng = np.zeros(E.STATE_SIZE, np.int16), np.array([seed], np.uint64)
    E.reset(st, rng, n)
    return st, rng


# ---- setup ----

@pytest.mark.parametrize("n", [2, 3, 4])
def test_setup_deals_two_cards_each_from_a_15_card_deck(n):
    st, _ = new_game(n)
    hands = st[E.HAND:E.HAND + 20].reshape(4, 5)
    assert hands.sum(1).tolist() == [2] * n + [0] * (4 - n)
    assert (hands.sum(0) + st[E.DECK:E.DECK + 5]).tolist() == [3] * 5


@pytest.mark.parametrize("n", [3, 4])
def test_everyone_starts_with_two_coins_at_larger_tables(n):
    st, _ = new_game(n)
    assert st[E.COINS:E.COINS + n].tolist() == [2] * n


def test_two_player_starter_gets_one_coin():
    for seed in range(20):
        st, _ = new_game(2, seed)
        cur = st[E.CUR]
        assert (st[E.COINS + cur], st[E.COINS + 1 - cur]) == (1, 2)


def test_starting_player_and_deal_vary():
    starts = {int(new_game(4, s)[0][E.CUR]) for s in range(60)}
    deals = {tuple(new_game(4, s)[0][E.HAND:E.HAND + 20]) for s in range(60)}
    assert starts == {0, 1, 2, 3} and len(deals) > 50


# ---- main actions ----

def test_legal_actions_with_two_coins():
    t = Table([[D, C], [A, S], [M, M]], coins=[2, 2, 2])
    assert t.legal() == {INCOME, AID, TAX, EXCH, steal(1), steal(2)}


def test_assassinate_needs_three_coins_and_coup_needs_seven():
    assert assassinate(1) in Table([[D, C], [A, S]], coins=[3, 2]).legal()
    t = Table([[D, C], [A, S]], coins=[6, 2])
    assert coup(1) not in t.legal()
    assert coup(1) in Table([[D, C], [A, S]], coins=[7, 2]).legal()


def test_ten_coins_forces_coup():
    assert Table([[D, C], [A, S], [M, M]], coins=[10, 2, 2]).legal() == {coup(1), coup(2)}


def test_dead_players_cannot_be_targeted():
    t = Table([[D, C], [], [M, M]], coins=[7, 0, 2], lost=[[], [A, S], []])
    assert {steal(2), assassinate(2), coup(2)} <= t.legal()
    assert not {steal(1), assassinate(1), coup(1)} & t.legal()


def test_income_adds_one_and_passes_the_turn():
    t = Table([[D, C], [A, S]]).play((0, INCOME))
    assert (t.coins(0), t.to_act, t.phase) == (3, 1, E.P_ACTION)


def test_turn_order_skips_dead_players():
    t = Table([[D, C], [], [M, M]], coins=[2, 0, 2], lost=[[], [A, S], []]).play((0, INCOME))
    assert t.to_act == 2


def test_coup_cannot_be_blocked_and_target_picks_the_card():
    t = Table([[D, C], [A, S]], coins=[7, 2]).play((0, coup(1)))
    assert (t.coins(0), t.to_act, t.phase, t.legal()) == (0, 1, E.P_LOSE, {card(A), card(S)})
    t.play((1, card(A)))
    assert (t.hand(1), t.lost(1), t.to_act, t.phase) == ([S], [A], 1, E.P_ACTION)


def test_losing_the_last_card_is_automatic():
    t = Table([[D, C], [A], [M, S]], coins=[7, 2, 2], lost=[[], [A], []]).play((0, coup(1)))
    assert (t.hand(1), t.lost(1), t.to_act, t.phase) == ([], [A, A], 2, E.P_ACTION)


def test_a_player_with_a_pair_is_still_asked_which_card_to_lose():
    t = Table([[D, C], [A, A]], coins=[7, 2]).play((0, coup(1)))
    assert (t.to_act, t.phase, t.legal()) == (1, E.P_LOSE, {card(A)})
    t.play((1, card(A)))
    assert (t.hand(1), t.lost(1)) == ([A], [A])


def test_foreign_aid_unblocked_adds_two():
    t = Table([[D, C], [A, S], [M, M]]).play((0, AID))
    assert t.legal() == {PASS, E.BLOCK_DUKE}, "foreign aid can be blocked but not challenged"
    t.play((1, PASS), (2, PASS))
    assert (t.coins(0), t.to_act) == (4, 1)


def test_tax_unchallenged_adds_three_after_everyone_is_asked():
    t = Table([[A, C], [A, S], [M, M]], cur=1).play((1, TAX))
    assert t.legal() == {PASS, CH}, "tax can be challenged but not blocked"
    t.play((2, PASS), (0, PASS))
    assert (t.coins(1), t.to_act) == (5, 2)


@pytest.mark.parametrize("have,taken", [(5, 2), (2, 2), (1, 1), (0, 0)])
def test_steal_takes_up_to_two(have, taken):
    t = Table([[C, D], [A, S]], coins=[2, have]).play((0, steal(1)), (1, PASS), (1, PASS))
    assert (t.coins(0), t.coins(1)) == (2 + taken, have - taken)


def test_targets_are_counted_from_the_actor():
    t = Table([[A, D], [A, S], [M, M]], cur=2, coins=[4, 4, 2])
    t.play((2, steal(1)), (0, PASS), (1, PASS), (0, PASS))
    assert (t.coins(0), t.coins(1), t.coins(2)) == (2, 4, 4)


# ---- challenges ----

def test_caught_bluff_costs_a_card_and_cancels_the_action():
    t = Table([[A, C], [A, S]]).play((0, TAX), (1, CH))
    assert (t.to_act, t.phase) == (0, E.P_LOSE)
    t.play((0, card(C)))
    assert (t.coins(0), t.lost(0), t.to_act) == (2, [C], 1)


def test_wrong_challenge_costs_the_challenger_and_action_stands():
    t = Table([[D, C], [A, S]]).play((0, TAX), (1, CH), (1, card(S)))
    assert (t.coins(0), t.lost(1), t.lost(0), t.to_act) == (5, [S], [], 1)


def test_proven_card_is_shuffled_back_and_replaced():
    seen = set()
    for seed in range(300):
        t = Table([[D, C], [A, S]], seed=seed).play((0, TAX), (1, CH), (1, card(S)))
        h = t.hand(0)
        assert len(h) == 2 and C in h
        h.remove(C)
        seen.add(h[0])
    assert seen == {D, A, C, M, S}, "the replacement is random and may be the same role"


def test_first_challenge_ends_the_asking():
    t = Table([[D, C], [A, S], [M, M]]).play((0, TAX), (1, CH), (1, card(A)))
    assert (t.to_act, t.phase) == (1, E.P_ACTION)


def test_assassination_refunded_when_the_bluff_is_caught():
    t = Table([[D, C], [A, S]], coins=[3, 2]).play((0, assassinate(1)))
    assert t.coins(0) == 0, "cost is paid when declared"
    t.play((1, CH), (0, card(D)))
    assert (t.coins(0), t.hand(1)) == (3, [A, S])


# ---- blocks ----

def test_only_the_target_may_block_steal_with_captain_or_ambassador():
    t = Table([[C, D], [A, S], [M, M]]).play((0, steal(2)), (1, PASS), (2, PASS))
    assert (t.to_act, t.phase, t.legal()) == (2, E.P_BLOCK, {PASS, E.BLOCK_CAPTAIN, E.BLOCK_AMBASSADOR})


def test_unchallenged_block_stops_the_action():
    t = Table([[C, D], [A, S], [M, M]])
    t.play((0, steal(2)), (1, PASS), (2, PASS), (2, E.BLOCK_AMBASSADOR))
    assert t.phase == E.P_CHALLENGE_BLOCK
    t.play((0, PASS), (1, PASS))
    assert (t.coins(0), t.coins(2), t.to_act) == (2, 2, 1)


def test_any_player_may_block_foreign_aid_and_anyone_may_challenge_the_block():
    t = Table([[C, D], [A, S], [M, M]]).play((0, AID), (1, PASS), (2, E.BLOCK_DUKE), (0, PASS), (1, CH), (2, card(M)))
    assert (t.lost(2), t.coins(0), t.to_act) == ([M], 4, 1), "bluffed block fails, aid goes through"


def test_true_block_stands_when_challenged():
    t = Table([[C, D], [D, S]]).play((0, AID), (1, E.BLOCK_DUKE), (0, CH), (0, card(C)))
    assert (t.coins(0), t.lost(0), t.to_act) == (2, [C], 1)
    assert len(t.hand(1)) == 2 and S in t.hand(1), "proven Duke was swapped"


def test_contessa_block_does_not_refund():
    t = Table([[A, D], [A, S]], coins=[3, 2]).play((0, assassinate(1)), (1, PASS))
    assert t.legal() == {PASS, E.BLOCK_CONTESSA}
    t.play((1, E.BLOCK_CONTESSA), (0, PASS))
    assert (t.coins(0), t.hand(1), t.to_act) == (0, [A, S], 1)


def test_assassination_unblocked_target_picks_the_card():
    t = Table([[A, D], [A, S]], coins=[3, 2]).play((0, assassinate(1)), (1, PASS), (1, PASS), (1, card(A)))
    assert (t.hand(1), t.coins(0)) == ([S], 0)


# ---- losing two cards to one assassination ----

def test_bluffing_contessa_and_being_caught_loses_both_cards():
    t = Table([[A, D], [A, C]], coins=[3, 5]).play((0, assassinate(1)), (1, PASS), (1, E.BLOCK_CONTESSA), (0, CH), (1, card(A)))
    assert (t.hand(1), t.phase, t.winner, t.coins(1)) == ([], E.P_OVER, 0, 0)


def test_target_may_still_block_after_losing_a_challenge():
    t = Table([[A, D], [A, S]], coins=[3, 2]).play((0, assassinate(1)), (1, CH), (1, card(A)))
    assert (t.to_act, t.phase) == (1, E.P_BLOCK)
    t.play((1, PASS))
    assert (t.hand(1), t.winner) == ([], 0)


def test_target_who_dies_challenging_ends_the_action():
    t = Table([[A, D], [S], [M, M]], coins=[3, 4, 2], lost=[[], [A], []])
    t.play((0, assassinate(1)), (1, CH))
    assert (t.hand(1), t.coins(1), t.to_act, t.phase) == ([], 0, 2, E.P_ACTION)


def test_steal_from_a_target_who_died_challenging_takes_nothing():
    t = Table([[C, D], [S], [M, M]], coins=[2, 4, 2], lost=[[], [A], []])
    t.play((0, steal(1)), (1, CH))
    assert (t.coins(0), t.coins(1), t.to_act) == (2, 0, 2)


def test_third_party_failed_challenge_still_lets_the_target_block():
    t = Table([[A, D], [C, S], [M, D]], coins=[3, 2, 2])
    t.play((0, assassinate(2)), (1, CH), (1, card(C)))
    assert (t.to_act, t.phase) == (2, E.P_BLOCK)


# ---- exchange ----

def test_exchange_draws_two_and_returns_two():
    t = Table([[M, D], [A, S]]).play((0, EXCH), (1, PASS))
    assert (t.phase, len(t.hand(0)), sum(t.deck)) == (E.P_EXCHANGE, 4, 9)
    while t.phase == E.P_EXCHANGE:
        t.play((0, min(t.legal())))
    assert (len(t.hand(0)), sum(t.deck), t.to_act) == (2, 11, 1)


def test_exchange_with_one_card_keeps_one():
    t = Table([[M], [A, S]], lost=[[D], []]).play((0, EXCH), (1, PASS))
    assert len(t.hand(0)) == 3
    while t.phase == E.P_EXCHANGE:
        t.play((0, min(t.legal())))
    assert len(t.hand(0)) == 1


def test_exchange_can_reach_every_pair_exactly_once():
    """Returning X then Y equals Y then X, so only one order is offered."""
    t = Table([[D, A], [S, S]])
    t.play((0, EXCH), (1, PASS))
    t.st[E.HAND:E.HAND + 5] = [1, 1, 1, 1, 0]
    outcomes = []
    for first in sorted(t.legal()):
        st1, rng1 = t.st.copy(), t.rng.copy()
        E.step(st1, rng1, first)
        m = np.zeros(E.N_ACTIONS, np.uint8)
        E.legal_mask(st1, m)
        outcomes += [(first, int(b)) for b in np.flatnonzero(m)]
    assert len(outcomes) == len({tuple(sorted(o)) for o in outcomes}) == 6


# ---- ending ----

def test_last_player_standing_wins():
    t = Table([[D, C], [S]], coins=[7, 2], lost=[[], [A]]).play((0, coup(1)))
    assert (t.phase, t.winner) == (E.P_OVER, 0)


def test_turn_limit_ends_with_no_winner():
    t = Table([[D, C], [A, S]])
    t.st[E.TURN] = E.MAX_TURNS - 1
    t.play((0, INCOME))
    assert (t.phase, t.winner) == (E.P_OVER, -1)


# ---- whole random games ----

@pytest.mark.parametrize("n", [2, 3, 4])
def test_random_games_keep_every_invariant(n):
    pick, finished, seen = np.random.default_rng(n), 0, set()
    for seed in range(400):
        st, rng = new_game(n, seed)
        for _ in range(5000):
            m = np.zeros(E.N_ACTIONS, np.uint8)
            E.legal_mask(st, m)
            p = st[E.TO_ACT]
            hand = st[E.HAND:E.HAND + 20].reshape(4, 5)
            lost = st[E.LOST:E.LOST + 20].reshape(4, 5)
            assert m.any() and hand[p].sum() > 0, "someone living always has a move"
            a = int(pick.choice(np.flatnonzero(m)))
            seen.add(a)
            E.step(st, rng, a)
            assert (hand.sum(0) + lost.sum(0) + st[E.DECK:E.DECK + 5] == 3).all(), "cards conserved"
            assert (st[E.COINS:E.COINS + 4] >= 0).all()
            extra = 0 if st[E.PHASE] != E.P_EXCHANGE else st[E.RETURNS]
            assert hand.sum() + lost.sum() == 2 * n + extra
            if st[E.PHASE] == E.P_OVER:
                break
        assert st[E.PHASE] == E.P_OVER
        if st[E.WINNER] >= 0:
            finished += 1
            assert np.flatnonzero(hand.sum(1)).tolist() == [st[E.WINNER]]
    assert finished >= 399
    expected = E.N_ACTIONS - 3 * (4 - n)
    assert len(seen) == expected, "every action at this table size gets used"


def test_same_seed_same_game():
    def run():
        st, rng = new_game(4, 7)
        pick = np.random.default_rng(0)
        for _ in range(40):
            if st[E.PHASE] == E.P_OVER: break
            m = np.zeros(E.N_ACTIONS, np.uint8)
            E.legal_mask(st, m)
            E.step(st, rng, int(pick.choice(np.flatnonzero(m))))
        return st.tolist()
    assert run() == run()
