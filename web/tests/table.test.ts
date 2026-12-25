import { describe, expect, it } from "vitest";
import * as E from "../lib/engine";
import { play, start, view } from "../lib/game";
import { advance, lay, provenCard, rows, COINS_IN_BOX } from "../lib/table";
import { line, opening, reply, say, verdict } from "../lib/words";
import type { Frame } from "../lib/types";

const sorted = (x: number[]) => [...x].sort((a, b) => a - b);

function* games(seats: number, count: number): Generator<Frame[]> {
  for (let k = 0; k < count; k++) {
    let { game, frames } = start(seats);
    const all = [...frames];
    while (game.status === "playing") {
      const legal = view(game).legal;
      ({ game, frames } = play(game, [legal[Math.floor(Math.random() * legal.length)]]));
      all.push(...frames);
    }
    yield all;
  }
}

describe("the cards and coins on the table", () => {
  it.each([2, 3, 4])("always match the game with %i players", (seats) => {
    for (const frames of games(seats, 12)) {
      let t = lay(frames[0].view);
      for (const f of frames.slice(1)) {
        const before = t;
        t = advance(t, f);
        const v = f.view;
        expect(sorted(t.cards.map((c) => c.id))).toEqual(Array.from({ length: 15 }, (_, i) => i));
        for (const p of v.players) {
          const held = t.cards.filter((c) => c.at === "held" && c.seat === p.seat), lost = t.cards.filter((c) => c.at === "lost" && c.seat === p.seat);
          expect(held.length).toBe(p.cards);
          expect(new Set([...held].map((c) => c.slot)).size).toBe(held.length);
          expect(sorted(lost.map((c) => c.role!))).toEqual(sorted(p.lost));
          expect(t.coins.filter((o) => o === p.seat).length).toBe(p.coins);
          if (p.seat === v.you) expect(sorted(held.map((c) => c.role!))).toEqual(sorted(v.hand));
          else if (!v.over) expect(held.every((c) => c.role === null)).toBe(true);
        }
        expect(t.coins.length).toBe(COINS_IN_BOX);
        // nobody's cards overlap: every card in a row has its own place
        const row = rows(t, v.you);
        for (const p of v.players) {
          const own = t.cards.filter((c) => c.seat === p.seat && (c.at === "held" || (c.at === "lost" && p.seat !== v.you)));
          expect(sorted(own.map((c) => row.get(c.id)!.place))).toEqual(own.map((_, i) => i));
          expect(own.every((c) => row.get(c.id)!.count === own.length)).toBe(true);
        }
        // a card that is face up stays where it is
        for (const c of before.cards) if (c.at === "lost") expect(t.cards.find((x) => x.id === c.id)).toEqual(c);
      }
    }
  });

  it("leaves the proven card on show when it ends the game", () => {
    let seen = 0;
    for (const frames of games(2, 60)) {
      let t = lay(frames[0].view);
      for (const f of frames.slice(1)) {
        const next = advance(t, f), e = f.event!;
        if (e.result === 1 && f.view.over) {
          const shown = provenCard(t, e.against!, e.role!, f.view.you);
          expect(next.cards.find((c) => c.id === shown)).toMatchObject({ at: "held", seat: e.against, role: e.role });
          seen++;
        }
        t = next;
      }
    }
    expect(seen).toBeGreaterThan(5);
  });

  it("swaps a proven card for a fresh one from the deck", () => {
    let seen = 0;
    for (const frames of games(3, 30)) {
      let t = lay(frames[0].view);
      for (const f of frames.slice(1)) {
        const next = advance(t, f), e = f.event!;
        if (e.result === 1 && !f.view.over) {
          const ids = (x: typeof t) => x.cards.filter((c) => c.at === "held" && c.seat === e.against).map((c) => c.id);
          const fresh = ids(next).filter((id) => !ids(t).includes(id));
          expect(fresh.length).toBeGreaterThanOrEqual(1);
          seen++;
        }
        t = next;
      }
    }
    expect(seen).toBeGreaterThan(5);
  });
});

describe("what people say", () => {
  const names = ["You", "Bot 1", "Bot 2", "Bot 3"];
  const e = (x: object) => ({ seat: 1, move: 0, target: null, role: null, against: null, result: 0 as const, lost: [], ...x });
  it("speaks claims in the first person and addresses you directly", () => {
    expect(say(e({ move: E.TAX, role: E.DUKE }), names, 0)).toBe("Tax! I have the Duke.");
    expect(say(e({ move: E.STEAL + 1, role: E.CAPTAIN, target: 0 }), names, 0)).toBe("Steal from you! I have the Captain.");
    expect(say(e({ move: E.STEAL, role: E.CAPTAIN, target: 2 }), names, 0)).toBe("Steal from Bot 2! I have the Captain.");
  });
  it("names the action, its target and the card it needs", () => {
    expect(line(e({ move: E.STEAL + 1, role: E.CAPTAIN, target: 0 }), names, 0)).toBe("Bot 1 uses Steal on you, claiming the Captain.");
    expect(line(e({ move: E.EXCHANGE, role: E.AMBASSADOR }), names, 0)).toBe("Bot 1 uses Exchange, claiming the Ambassador.");
    expect(line(e({ move: E.FOREIGN_AID }), names, 0)).toBe("Bot 1 asks for Foreign Aid.");
  });
  it("writes the log in plain sentences, with grammar that fits you and them", () => {
    expect(line(e({ move: E.TAX, role: E.DUKE }), names, 0)).toBe("Bot 1 uses Tax, claiming the Duke.");
    expect(line(e({ seat: 0, move: E.TAX, role: E.DUKE }), names, 0)).toBe("You use Tax, claiming the Duke.");
    expect(line(e({ move: E.CHALLENGE, role: E.DUKE, against: 0, result: 2, lost: [{ seat: 0, role: 4 }] }), names, 0)).toBe("Bot 1 challenges you. You were bluffing the Duke. You lose the Contessa.");
    expect(line(e({ seat: 0, move: E.CHALLENGE, role: E.CAPTAIN, against: 2, result: 1 }), names, 0)).toBe("You challenge Bot 2, who really had the Captain and swaps it for a new card.");
    expect(line(e({ move: E.CHALLENGE, role: E.DUKE, against: 0, result: 1 }), names, 0)).toBe("Bot 1 challenges you. You really had the Duke and swap it for a new card.");
    const both = (a: number, b: number) => e({ seat: 0, move: E.CHALLENGE, role: E.CONTESSA, against: 1, result: 2, lost: [{ seat: 1, role: a }, { seat: 1, role: b }] });
    expect(line(both(0, 0), names, 0)).toBe("You challenge Bot 1. Bot 1 was bluffing the Contessa. Bot 1 loses both Dukes.");
    expect(line(both(0, 2), names, 0)).toBe("You challenge Bot 1. Bot 1 was bluffing the Contessa. Bot 1 loses the Duke and the Captain.");
  });
  it("doesn't say how a challenge went before the card is shown", () => {
    for (const result of [1, 2] as const) {
      expect(opening(e({ seat: 0, move: E.CHALLENGE, role: E.CONTESSA, against: 1, result, lost: [{ seat: 1, role: 0 }] }), names, 0)).toBe("You challenge Bot 1.");
      expect(opening(e({ move: E.CHALLENGE, role: E.DUKE, against: 0, result }), names, 0)).toBe("Bot 1 challenges you.");
    }
    expect(opening(e({ move: E.TAX, role: E.DUKE }), names, 0)).toBe("Bot 1 uses Tax, claiming the Duke.");
  });
  it("mentions the swap only while the game goes on", () => {
    const c = e({ seat: 0, move: E.CHALLENGE, role: E.CONTESSA, against: 1, result: 1, lost: [{ seat: 0, role: 2 }] });
    expect(line(c, names, 0, true)).toBe("You challenge Bot 1, who really had the Contessa. You lose the Captain.");
    expect(verdict(c, names, 0, true)).toBe("Bot 1 had the Contessa");
  });
  it("has the accused answer a challenge, unless that's you", () => {
    const c = (against: number, result: 1 | 2) => e({ seat: 2, move: E.CHALLENGE, role: E.DUKE, against, result });
    expect(reply(c(1, 1), 0)).toBe("Here's my Duke.");
    expect(reply(c(1, 2), 0)).toBe("You caught me.");
    expect(reply(c(0, 1), 0)).toBe("");
    expect(verdict(c(1, 1), names, 0)).toBe("Bot 1 had the Duke, and swaps it for a new card");
    expect(verdict(c(1, 2), names, 0)).toBe("Bot 1 was bluffing");
    expect(verdict(c(0, 2), names, 0)).toBe("You were bluffing");
  });
  it("has words for every move, without naming a returned card", () => {
    for (const seats of [2, 3, 4]) for (const frames of games(seats, 4)) for (const f of frames) if (f.event && f.event.move !== E.PASS) {
      expect(line(f.event, names, f.view.you)).toMatch(/^\S.*\.$/);
      if (f.event.move === E.EV_RETURN) expect(line(f.event, names, f.view.you)).not.toMatch(/Duke|Assassin|Captain|Ambassador|Contessa/);
    }
  });
});
