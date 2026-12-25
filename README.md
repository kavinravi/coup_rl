# Coup RL

A bot that learns to play [Coup](RULES.md) by playing against itself. One network plays 2, 3 and 4 player tables.

Coup is a POMDP: you never see your opponents' cards, only what they claim. So the bot has a memory (a GRU) that follows every public move of the game, and it plays a mixed strategy, meaning it bluffs and challenges at random with learned probabilities.

## Layout

| File | What it does |
| --- | --- |
| `RULES.md` | The exact rules, including the few house decisions |
| `coup/engine.py` | Rules engine. A game is one flat array, stepped by Numba |
| `coup/env.py` | What each player can see, and thousands of games in parallel |
| `coup/model.py` | The network: encoder, GRU memory, policy, critic, belief about hidden cards |
| `coup/train.py` | Self-play PPO |
| `coup/bots.py` | Five scripted bots used as yardsticks |
| `coup/habits.py` | Guests: opponents with random human-like habits, for the second training round |
| `coup/evaluate.py` | Matches between checkpoints and bots |
| `coup/stats.py` | Bluff and challenge rates for the charts |
| `coup/export.py` | Writes the trained networks, and test cases for them, into `web/` |
| `web/` | The site: a 3D table in the browser, with the rules and bots on the server |

## Use

```bash
pip install -r requirements.txt
python -m pytest                                    # rules, hidden-information and training tests
python -m coup.train --name main                    # train; writes runs/main
tensorboard --logdir runs                           # watch at http://localhost:6006
python -m coup.evaluate runs/main/latest.pt         # win rates against every scripted bot
```

Continue a stopped run with `--resume runs/main/latest.pt`. Every setting is listed by `python -m coup.train --help`.

### Second round: guests

Self-play only ever meets itself. This round seats one guest with made-up habits in half of the games, starting from the first round's bot:

```bash
python -m coup.train --name guests --init runs/main/final.pt --guest-frac 0.15 --quirky-frac 0.35 --pool-frac 0.15 --entropy 0.1 --lr 3e-4 --lr-end 3e-5 --total 1.1e9
```

### How beatable is it?

Beating scripted bots proves little. The stronger test freezes the bot and trains a second one whose only goal is to beat it:

```bash
python -m coup.train --name exploit --seats 2 --opponent runs/main/latest.pt --init runs/main/latest.pt
```

In 1v1, a perfect player would hold that attacker to 50%.

## Results

The self-play bot (`main`) plays 1v1 and the guest-trained bot (`guests`) plays 3 and 4 player tables. Each number is how often one opponent wins against a table of our bots, so lower is better for the bot.

| Opponent | 2 players | 3 players | 4 players |
| --- | --- | --- | --- |
| An even match | 50% | 33% | 25% |
| Best of the five scripted bots | 36% | 10% | 6% |
| Guest with random habits | 24% | 6% | 3% |
| Attacker trained only to beat this bot | 59% | 44% | 32% |

Guest training makes the bot better against odd players at every table size, but in 1v1 its attacker wins 69%, so `main` keeps that seat.

Challenges get rarer in training and better chosen. From early to late in `main`, the share of claims it challenges falls from 28% to 22% (2 players), 15% to 10% (3) and 14% to 6% (4). Over the same stretch, the change in win chance from each challenge it makes goes from +2 to +5, 0 to +6 and -3 to +3 points.

## Reading the charts

- `win_rate_*`: against scripted bots. An even match is 50% against 1 bot, 33% against 2, 25% against 3.
- `win_rate_*/vs_self_from_halfway_back`: against its own version from halfway through the run. Above even means it is still improving.
- `guest_wins_*`: one outsider against a table of our bots, like the app. Lower is better for the bot. An even match is 50%, 33% and 25%.
- `bluff_rate_*`: how often each claim is a lie. `challenges_*`: how often it calls a claim, and how often it is right.
- `training/critic_explains`: how well it predicts who will win, where 1 is perfect.

## The site

`web/` is a Next.js app. One person plays 1-3 bots, picks the table size from a dropdown, and signs in with only a name. Names match whatever their capitals and spacing, and a known name asks "Is that you?" first.

```bash
cd web && pnpm install
pnpm dev                                            # http://localhost:3000, with a local database in web/.data
pnpm test                                           # rules and bots checked against Python, plus whole games
```

The rules and the bots run only on the server, so a browser never receives a hidden card and can't invent a win. Both are TypeScript ports. `coup/export.py` writes games and probabilities from the Python version, and the tests replay them:

```bash
python -m coup.export                               # --solo runs/main/final.pt --table runs/guests/final.pt
```

| File | What it does |
| --- | --- |
| `web/lib/engine.ts`, `web/lib/net.ts` | The ported rules and network |
| `web/lib/game.ts` | Plays the bots and works out what the person may see |
| `web/lib/store.ts`, `web/lib/db.ts` | Sign-in, turns and the Postgres connection |
| `web/lib/table.ts` | Which card and coin goes where |
| `web/components/Scene.tsx` | The 3D table |

It uses the Postgres at `DATABASE_URL` when that is set. The live site is https://play-coup-rl.vercel.app, with a free Neon database that only production is connected to, so playing locally never touches it. From `web/`:

```bash
vercel env pull .env.neon --environment production  # the database address; Next.js doesn't read this file
pnpm setup-db                                       # create the tables, once
vercel deploy --prod                                # publish
```

### Pictures

The card pictures aren't in this repository, because the art belongs to its publisher, Indie Boards & Cards. To run the site with pictures, put your own in `web/public/cards/`: `duke.webp`, `assassin.webp`, `captain.webp`, `ambassador.webp` and `contessa.webp` (630x880), a small `-face.webp` crop of each, and `back.webp`. The wood and the lighting are CC0, from Poly Haven.
