/** What people say out loud, and the written record of it. */
import * as E from "./engine";
import type { Event } from "./types";

/** What each action is called and what it does, in the same words everywhere on the site. */
export const ABILITIES: Record<number, { name: string; does: string }> = {
  [E.K_INCOME]: { name: "Income", does: "take 1 coin" },
  [E.K_AID]: { name: "Foreign Aid", does: "take 2 coins" },
  [E.K_TAX]: { name: "Tax", does: "take 3 coins" },
  [E.K_STEAL]: { name: "Steal", does: "take 2 coins from a player" },
  [E.K_ASSASSINATE]: { name: "Assassinate", does: "pay 3 coins, a player loses a card" },
  [E.K_EXCHANGE]: { name: "Exchange", does: "draw 2 cards, then return 2" },
  [E.K_COUP]: { name: "Coup", does: "pay 7 coins, a player loses a card" },
};

const the = (role: number) => `the ${E.ROLE_NAMES[role]}`;
const kindOf = (move: number) => (move < E.STEAL ? move : E.K_STEAL + Math.floor((move - E.STEAL) / 3));

/** Spoken by the player who moves. `you` is the seat of the person at the screen. */
export function say(e: Event, names: string[], you: number): string {
  const whom = e.target === you ? "you" : e.target === null ? "" : names[e.target];
  if (e.move < E.PASS) {
    switch (kindOf(e.move)) {
      case E.K_INCOME: return "Income. I take 1 coin.";
      case E.K_AID: return "Foreign Aid. I take 2 coins.";
      case E.K_TAX: return "Tax! I have the Duke.";
      case E.K_EXCHANGE: return "Exchange. I have the Ambassador.";
      case E.K_STEAL: return `Steal from ${whom}! I have the Captain.`;
      case E.K_ASSASSINATE: return `Assassinate ${whom}! I have the Assassin.`;
      default: return `Coup against ${whom}!`;
    }
  }
  if (e.move === E.PASS) return "I allow it.";
  if (e.move === E.CHALLENGE) return `Challenge! I don't believe ${e.against === you ? "you" : names[e.against!]}.`;
  if (e.move <= E.BLOCK_CONTESSA) return `Blocked. I have ${the(e.role!)}.`;
  return "";
}

/** What the accused says once a challenge is settled. */
export const reply = (e: Event, you: number): string =>
  e.against === you ? "" : e.result === 1 ? `Here's my ${E.ROLE_NAMES[e.role!]}.` : "You caught me.";

/** The outcome of a challenge in a few words. A proven card is swapped for a new one, unless that ended the game. */
export const verdict = (e: Event, names: string[], you: number, ended = false): string =>
  `${names[e.against!]} ${e.result === 1 ? `had ${the(e.role!)}${ended ? "" : e.against === you ? ", and swap it for a new card" : ", and swaps it for a new card"}` : e.against === you ? "were bluffing" : "was bluffing"}`;

/** What a move looks like before anyone has reacted to it. */
export const opening = (e: Event, names: string[], you: number): string => line({ ...e, lost: [], result: 0 }, names, you);

/** One sentence or two for the log. */
export function line(e: Event, names: string[], you: number, ended = false): string {
  const me = e.seat === you, who = me ? "You" : names[e.seat];
  const v = (base: string, s = base + "s") => (me ? base : s);
  const obj = (s: number) => (s === you ? "you" : names[s]);
  const losses = [...new Set(e.lost.map((x) => x.seat))].map((seat) => {
    const [a, b] = e.lost.filter((x) => x.seat === seat).map((x) => x.role);
    return `${seat === you ? "You lose" : `${names[seat]} loses`} ${b === undefined ? the(a) : a === b ? `both ${E.ROLE_NAMES[a]}s` : `${the(a)} and ${the(b)}`}.`;
  }).join(" ");
  const add = (s: string) => (losses ? `${s} ${losses}` : s);
  if (e.move < E.PASS) {
    switch (kindOf(e.move)) {
      case E.K_INCOME: return `${who} ${v("take")} Income.`;
      case E.K_AID: return `${who} ${v("ask")} for Foreign Aid.`;
      case E.K_COUP: return add(`${who} ${v("launch", "launches")} a Coup against ${obj(e.target!)}.`);
      default: return `${who} ${v("use")} ${ABILITIES[kindOf(e.move)].name}${e.target === null ? "" : ` on ${obj(e.target)}`}, claiming ${the(e.role!)}.`;
    }
  }
  if (e.move === E.PASS) return add(`${who} ${v("allow")} it.`);
  if (e.move === E.CHALLENGE) {
    const start = `${who} ${v("challenge")} ${obj(e.against!)}`;
    if (e.result === 0) return `${start}.`; // not settled yet, so say nothing about it
    if (e.result === 1) return add(e.against === you ? `${start}. You really had ${the(e.role!)}${ended ? "" : " and swap it for a new card"}.` : `${start}, who really had ${the(e.role!)}${ended ? "" : " and swaps it for a new card"}.`);
    return add(`${start}. ${e.against === you ? "You were" : `${names[e.against!]} was`} bluffing ${the(e.role!)}.`);
  }
  if (e.move <= E.BLOCK_CONTESSA) return `${who} ${v("block")}, claiming ${the(e.role!)}.`;
  if (e.move === E.EV_RETURN) return `${who} ${v("return")} a card to the deck.`;
  return losses || `${who} ${v("lose")} a card.`;
}
