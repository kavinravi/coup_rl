/**
 * A second opinion on the rules. This referee is written from the rulebook, in the order things happen at a table,
 * and shares no logic with lib/engine.ts. It watches real games against the bots and must agree with every step:
 * whose turn it is to speak, what they may do, and everyone's coins and cards afterwards.
 */
import { describe, expect, it } from "vitest";
import * as E from "../lib/engine";
import { play, start, view, type Saved } from "../lib/game";
import type { Event, Frame, View } from "../lib/types";

type Ask = { who: number; may: number[] | "a card" };
type Books = { coins: number[]; cards: number[]; lost: number[][]; turn: number; winner: number | null };

function* referee(seats: number, first: number, books: Books): Generator<Ask, void, Event> {
  const { coins, cards, lost } = books;
  const others = (p: number) => Array.from({ length: seats - 1 }, (_, k) => (p + k + 1) % seats).filter((q) => cards[q] > 0);
  const alone = () => cards.filter((c) => c > 0).length === 1;
  let last: Event, seen = 0; // the event being judged, and how many of its lost cards are accounted for

  const hear = function* (who: number, may: Ask["may"]): Generator<Ask, Event, Event> {
    if (last) expect(last.lost.length, "cards lost in one move").toBe(seen);
    last = yield { who, may };
    seen = 0;
    return last;
  };
  /** The player picks which card, unless there is only one left. */
  const loseCard = function* (p: number) {
    if (cards[p] === 2) yield* hear(p, "a card");
    const x = last.lost[seen++];
    expect(x?.seat, "who loses a card").toBe(p);
    lost[p].push(x.role);
    if (--cards[p] === 0) coins[p] = 0;
  };
  /** Everyone else in turn may call the claim. Returns whether play goes on with it: not if it was false, or if the call ended the game. */
  const claimStands = function* (p: number, role: number, refund = 0) {
    for (const q of others(p)) {
      const e = yield* hear(q, [E.PASS, E.CHALLENGE]);
      if (e.move === E.PASS) continue;
      expect([e.against, e.role]).toEqual([p, role]);
      if (e.result === 2) coins[p] += refund; // a cancelled action costs nothing
      yield* loseCard(e.result === 1 ? q : p);
      return e.result === 1 && !alone();
    }
    return true;
  };
  /** These players in turn may block. Returns whether the action was stopped. */
  const blocked = function* (by: number[], blocks: [number, number][]) {
    for (const q of by) {
      const e = yield* hear(q, [E.PASS, ...blocks.map(([move]) => move)]);
      if (e.move === E.PASS) continue;
      return (yield* claimStands(q, blocks.find(([move]) => move === e.move)![1])) || alone();
    }
    return false;
  };

  for (let p = first; ; p = others(p)[0], books.turn++) {
    if (alone()) { books.winner = p; return; }
    const at = (move: number) => others(p).map((q) => move + ((q - p + seats) % seats) - 1);
    const e = yield* hear(p, coins[p] >= 10 ? at(E.COUP)
      : [E.INCOME, E.FOREIGN_AID, E.TAX, E.EXCHANGE, ...at(E.STEAL), ...(coins[p] >= 3 ? at(E.ASSASSINATE) : []), ...(coins[p] >= 7 ? at(E.COUP) : [])]);
    const t = e.target!;
    if (e.move === E.INCOME) coins[p] += 1;
    else if (e.move === E.FOREIGN_AID) { if (!(yield* blocked(others(p), [[E.BLOCK_DUKE, E.DUKE]]))) coins[p] += 2; }
    else if (e.move === E.TAX) { if (yield* claimStands(p, E.DUKE)) coins[p] += 3; }
    else if (e.move === E.EXCHANGE) {
      if (yield* claimStands(p, E.AMBASSADOR)) { yield* hear(p, "a card"); yield* hear(p, "a card"); }
    } else if (e.move < E.ASSASSINATE) {
      if ((yield* claimStands(p, E.CAPTAIN)) && cards[t] && !(yield* blocked([t], [[E.BLOCK_CAPTAIN, E.CAPTAIN], [E.BLOCK_AMBASSADOR, E.AMBASSADOR]])) && cards[t]) {
        const got = Math.min(2, coins[t]);
        coins[t] -= got; coins[p] += got;
      }
    } else if (e.move < E.COUP) {
      coins[p] -= 3;
      if ((yield* claimStands(p, E.ASSASSIN, 3)) && cards[t] && !(yield* blocked([t], [[E.BLOCK_CONTESSA, E.CONTESSA]])) && cards[t]) yield* loseCard(t);
    } else { coins[p] -= 7; yield* loseCard(t); }
    if (alone()) { books.winner = cards.findIndex((c) => c > 0); expect(last!.lost.length).toBe(seen); return; }
  }
}

const sorted = (x: number[]) => [...x].sort((a, b) => a - b);

function judge(seats: number, choose: (v: View) => number) {
  let { game, frames } = start(seats);
  const all: Frame[] = [...frames];
  while (game.status === "playing") {
    ({ game, frames } = play(game, [choose(view(game))]));
    all.push(...frames);
  }
  const first = all[0].view, books: Books = { coins: first.players.map((p) => p.coins), cards: Array(seats).fill(2), lost: Array.from({ length: seats }, () => []), turn: 0, winner: null };
  expect(books.coins).toEqual(Array.from({ length: seats }, (_, s) => (seats === 2 && s === first.current ? 1 : 2)));
  const ref = referee(seats, first.current, books);
  let asked = ref.next();
  for (const [i, f] of all.entries()) {
    if (i) asked = ref.next(f.event!);
    const v = f.view;
    if (game.status === "drawn" && v.over) break; // the 200 turn limit is ours, not the rulebook's
    expect({ coins: v.players.map((p) => p.coins), cards: v.players.map((p) => (v.phase === E.P_EXCHANGE && p.seat === v.toAct ? 0 : p.cards)), lost: v.players.map((p) => sorted(p.lost)), turn: v.over ? books.turn : v.turn, winner: v.winner, over: v.over })
      .toEqual({ coins: books.coins, cards: books.cards.map((c, s) => (v.phase === E.P_EXCHANGE && s === v.toAct ? 0 : c)), lost: books.lost.map(sorted), turn: books.turn, winner: books.winner, over: !!asked.done });
    if (asked.done) break;
    expect(v.toAct, "who speaks next").toBe(asked.value.who);
    if (v.toAct !== v.you) { expect(v.legal).toEqual([]); continue; }
    if (asked.value.may !== "a card") expect(sorted(v.legal), "what you may do").toEqual(sorted(asked.value.may));
    else for (const a of v.legal) expect(v.hand).toContain(a - E.CARD);
    expect(v.legal.length).toBeGreaterThan(0);
  }
  return game;
}

/** The hidden side: three of each card at all times, and a challenge is settled by what the player really holds. */
function audit(g: Saved) {
  const rng = { x: BigInt(g.seed) }, st = E.reset(rng, g.seats), called = { honest: 0, bluff: 0 };
  let k = 0;
  for (const a of g.moves) {
    const before = st.slice(), e = (E.step(st, rng, a), g.log[k++]);
    for (let r = 0; r < 5; r++) {
      let n = st[E.DECK + r];
      for (let p = 0; p < g.seats; p++) n += st[E.HAND + 5 * p + r] + st[E.LOST + 5 * p + r];
      expect(n, "copies of each card").toBe(3);
    }
    if (e.move !== E.CHALLENGE) continue;
    const held = before[E.HAND + 5 * e.against! + e.role!] > 0;
    expect(e.result).toBe(held ? 1 : 2);
    called[held ? "honest" : "bluff"]++;
  }
  return called;
}

describe("an independent referee agrees with every step", () => {
  const pick = <T,>(xs: T[]) => xs[Math.floor(Math.random() * xs.length)];
  const styles: [string, (v: View) => number][] = [
    ["anything goes", (v) => pick(v.legal)],
    ["challenges and blocks everything", (v) => (v.legal.includes(E.CHALLENGE) ? E.CHALLENGE : pick(v.legal.filter((a) => a >= E.BLOCK_DUKE && a <= E.BLOCK_CONTESSA).length ? v.legal.filter((a) => a >= E.BLOCK_DUKE) : v.legal))],
    ["saves up and attacks", (v) => { const hits = v.legal.filter((a) => a >= E.ASSASSINATE && a < E.PASS); return hits.length ? pick(hits) : v.legal.includes(E.PASS) ? pick([E.PASS, E.PASS, ...v.legal]) : v.legal.includes(E.TAX) ? pick([E.TAX, E.INCOME]) : pick(v.legal); }],
  ];
  for (const seats of [2, 3, 4]) it.each(styles)(`${seats} players: %s`, (_, choose) => {
    const called = { honest: 0, bluff: 0 };
    for (let k = 0; k < 60 / seats; k++) { const c = audit(judge(seats, choose)); called.honest += c.honest; called.bluff += c.bluff; }
    expect(called.honest + called.bluff).toBeGreaterThan(0);
  });
});
