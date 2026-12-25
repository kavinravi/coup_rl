/**
 * Which physical card and coin is where. The server says what happened; this decides which of the
 * 15 cards and 50 coins move, so that the 3D table can show it the way it would look for real.
 */
import type { Frame, View } from "./types";

export const COINS_IN_BOX = 50;
export const TREASURY = -1;

export type Card = {
  id: number;
  at: "deck" | "held" | "lost";
  seat: number; // -1 in the deck
  slot: number; // place in the hand, among the lost cards, or height in the deck
  role: number | null; // only when you can see it
};
export type Layout = { cards: Card[]; coins: number[] }; // coins[i] is who has coin i

const held = (cards: Card[], seat: number) => cards.filter((c) => c.at === "held" && c.seat === seat).sort((a, b) => a.slot - b.slot);
const deck = (cards: Card[]) => cards.filter((c) => c.at === "deck").sort((a, b) => a.slot - b.slot);

function draw(cards: Card[], seat: number, role: number | null) {
  const card = deck(cards).at(-1)!, taken = new Set(held(cards, seat).map((c) => c.slot));
  let slot = 0;
  while (taken.has(slot)) slot++;
  Object.assign(card, { at: "held", seat, slot, role });
}

/** Back into the deck, at the bottom so that the next draw is visibly another card. */
function putBack(cards: Card[], card: Card) {
  for (const c of deck(cards)) c.slot++;
  Object.assign(card, { at: "deck", seat: -1, slot: 0, role: null });
}

/** Make the hands match what the server says, moving as few cards as possible. */
function settle(cards: Card[], v: View) {
  const missing = new Map<number, number[]>();
  for (const p of v.players) {
    if (p.seat === v.you) {
      const want = [...v.hand];
      for (const c of held(cards, p.seat)) {
        const k = want.indexOf(c.role!);
        if (k >= 0) want.splice(k, 1);
        else putBack(cards, c);
      }
      missing.set(p.seat, want);
    } else {
      let mine = held(cards, p.seat);
      while (mine.length > p.cards) { putBack(cards, mine.pop()!); mine = held(cards, p.seat); }
    }
  }
  for (const p of v.players) {
    if (p.seat === v.you) for (const role of missing.get(p.seat)!) draw(cards, p.seat, role);
    else while (held(cards, p.seat).length < p.cards) draw(cards, p.seat, null);
  }
}

function pay(coins: number[], v: View): number[] {
  const out = [...coins], count = (o: number) => out.filter((x) => x === o).length;
  const from: number[] = [], short: number[] = [];
  for (const p of v.players) {
    const d = p.coins - count(p.seat);
    for (let k = 0; k < Math.abs(d); k++) (d > 0 ? short : from).push(p.seat);
  }
  const last = (o: number) => out.lastIndexOf(o);
  for (const seat of short) out[last(from.length ? from.pop()! : TREASURY)] = seat; // stolen coins go hand to hand
  for (const seat of from) out[last(seat)] = TREASURY;
  return out;
}

/** The table as it stands, for a new or resumed game. */
export function lay(v: View): Layout {
  const cards: Card[] = Array.from({ length: 15 }, (_, id) => ({ id, at: "deck", seat: -1, slot: id, role: null }));
  for (const p of v.players) p.lost.forEach((role, slot) => Object.assign(deck(cards).at(-1)!, { at: "lost", seat: p.seat, slot, role }));
  settle(cards, v);
  return { cards, coins: pay(Array(COINS_IN_BOX).fill(TREASURY), v) };
}

/** Everything still in the box, for the lobby. */
export const empty = (): Layout => ({
  cards: Array.from({ length: 15 }, (_, id) => ({ id, at: "deck", seat: -1, slot: id, role: null })), coins: Array(COINS_IN_BOX).fill(TREASURY),
});

export function advance(t: Layout, { event: e, view: v }: Frame): Layout {
  const cards = t.cards.map((c) => ({ ...c }));
  const shown = e?.result === 1 && e.against !== null ? provenCard(t, e.against, e.role!, v.you) : -1;
  if (e?.result === 1 && e.against !== null && !v.over) { // the proven card goes back and is replaced
    const theirs = held(cards, e.against);
    const card = theirs.find((c) => c.id === shown) ?? theirs[0];
    putBack(cards, card);
    if (e.against !== v.you) draw(cards, e.against, null);
  }
  for (const x of e?.lost ?? []) {
    const theirs = held(cards, x.seat), card = theirs.find((c) => c.role === x.role) ?? theirs.at(-1)!;
    Object.assign(card, { at: "lost", slot: cards.filter((c) => c.at === "lost" && c.seat === x.seat).length, role: x.role });
  }
  settle(cards, v);
  if (v.revealed) for (const r of v.revealed) {
    const left = [...r.cards], theirs = held(cards, r.seat), proven = theirs.find((c) => c.id === shown);
    if (proven) proven.role = left.splice(left.indexOf(e!.role!), 1)[0]; // it's already face up
    for (const c of theirs) if (c !== proven) c.role = left.shift()!;
  }
  return { cards, coins: pay(t.coins, v) };
}

/** Which card a player turns over to prove a claim. */
export function provenCard(t: Layout, seat: number, role: number, you: number): number {
  const theirs = held(t.cards, seat);
  return (seat === you ? theirs.find((c) => c.role === role) : theirs.at(-1))?.id ?? -1;
}

/** Each card's place in its row: your own hand, or an opponent's cards with the lost ones on the right. */
export function rows(t: Layout, you: number): Map<number, { place: number; count: number }> {
  const out = new Map<number, { place: number; count: number }>();
  for (const seat of new Set(t.cards.filter((c) => c.at !== "deck").map((c) => c.seat))) {
    const lost = t.cards.filter((c) => c.at === "lost" && c.seat === seat).sort((a, b) => b.slot - a.slot);
    const row = seat === you ? held(t.cards, seat) : [...held(t.cards, seat), ...lost];
    row.forEach((c, place) => out.set(c.id, { place, count: row.length }));
  }
  return out;
}
