# Coup rules, as implemented

This is the spec for `coup/engine.py`. Every rule here has a test in `tests/test_engine.py`.

## Setup

- 2-4 players. 15 cards: 3 each of Duke, Assassin, Captain, Ambassador, Contessa.
- Each player gets 2 face-down cards (influence) and 2 coins. In a 2-player game the starting player gets 1 coin.
- The rest is the court deck. The starting player is random.
- A player who loses both cards is out, and their coins go back to the treasury. Last player standing wins.

## Actions

On your turn you must take exactly one action. With 10 or more coins you must Coup.

| Action      | Cost | Claims     | Effect                                        | Blocked by (claim)                  |
| ----------- | ---- | ---------- | --------------------------------------------- | ----------------------------------- |
| Income      | 0    | nothing    | +1 coin                                       | nobody                              |
| Foreign Aid | 0    | nothing    | +2 coins                                      | any player: Duke                    |
| Coup        | 7    | nothing    | target loses a card                           | nobody                              |
| Tax         | 0    | Duke       | +3 coins                                      | nobody                              |
| Assassinate | 3    | Assassin   | target loses a card                           | target only: Contessa               |
| Steal       | 0    | Captain    | take up to 2 coins from the target            | target only: Captain or Ambassador  |
| Exchange    | 0    | Ambassador | draw 2 cards, then return any 2 to the deck   | nobody                              |

You may claim any role whether or not you hold it.

## Order of play for one action

1. The action is declared. Any cost is paid now.
2. **Challenge the action** (only if it claims a role). Every other living player is asked in turn order, starting with the next seat after the claimant. The first challenge ends the asking.
3. **Block** (only if it can be blocked). For Foreign Aid, every other living player is asked in turn order. For Steal and Assassinate, only the target is asked. A block names the role it claims.
4. **Challenge the block.** Every other living player is asked in turn order, starting with the next seat after the blocker.
5. The action takes effect, unless it was successfully challenged or a block stood.

## Challenges

- **The claim was true:** the challenger loses a card. The claimant shuffles the proven card into the deck and draws a replacement. Play then carries on: a proven action moves to the block step, and a proven block stands.
- **The claim was a bluff:** the claimant loses a card. A bluffed action is cancelled. A bluffed block fails, so the action takes effect.

## Details that are easy to get wrong

- A player losing one of two cards always chooses which, and is asked even if both match. Otherwise the others could tell it was a pair.
- Assassinate's 3 coins are refunded if the Assassin claim is successfully challenged. They are not refunded if Contessa blocks it.
- You can lose both cards to one assassination: by challenging a real Assassin and then being hit, or by being caught bluffing Contessa and then being hit.
- Exchange always draws 2 and returns 2, so your number of cards does not change.
- Stealing from a player with 1 coin takes 1, and from a player with 0 coins takes 0.

## House decisions

The rulebook text we checked does not settle these, so they are our calls:

- The target may still block after a challenge to the action has failed, even if the target was the one who challenged.
- Players are asked to challenge or block one at a time in turn order, not all at once.
- A game that reaches 200 turns ends with no winner. This only exists to stop endless stealing back and forth.
