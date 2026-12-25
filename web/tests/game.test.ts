import { afterEach, describe, expect, it, vi } from "vitest";
import { blocksAhead } from "../lib/blocks";
import * as E from "../lib/engine";
import { play, start, view, type Saved } from "../lib/game";

// With `last` on, bots always take the last move open to them, so a bot that may challenge does.
const dice = vi.hoisted(() => ({ last: false }));
vi.mock("node:crypto", async (original) => {
  const real = await original<typeof import("node:crypto")>();
  return { ...real, randomInt: (n: number) => (dice.last ? n - 1 : real.randomInt(n)) };
});
afterEach(() => { dice.last = false; });

const pick = <T,>(xs: T[]) => xs[Math.floor(Math.random() * xs.length)];

function finish(seats: number, onStep?: (g: Saved, frames: ReturnType<typeof start>["frames"]) => void) {
  let { game, frames } = start(seats);
  onStep?.(game, frames);
  while (game.status === "playing") {
    ({ game, frames } = play(game, [pick(view(game).legal)]));
    onStep?.(game, frames);
  }
  return game;
}

describe("a game against the bots", () => {
  it.each([2, 3, 4])("with %i seats stops only when it is your move, and always ends", (seats) => {
    for (let k = 0; k < 8; k++) {
      const end = finish(seats, (g, frames) => {
        const v = view(g);
        if (g.status === "playing") {
          expect(v.toAct).toBe(g.human);
          expect(v.legal.length).toBeGreaterThan(0);
        }
        if (g.status === "playing") expect(frames.at(-1)!.view).toEqual(v);
      });
      expect(end.status).toBe(view(end).winner === end.human ? "won" : view(end).winner === null ? "drawn" : "lost");
    }
  });

  it("never sends the browser a card you could not see", () => {
    for (let k = 0; k < 6; k++) {
      finish(4, (g, frames) => {
        for (const f of frames) {
          expect(Object.keys(f.view).sort()).toEqual(["block", "current", "hand", "legal", "over", "pending", "phase", "players", "revealed", "seats", "toAct", "turn", "winner", "you"]);
          for (const p of f.view.players) expect(Object.keys(p).sort()).toEqual(["cards", "coins", "lost", "seat"]);
          if (!f.view.over) expect(f.view.revealed).toBeNull();
          if (f.event) {
            expect(Object.keys(f.event).sort()).toEqual(["against", "lost", "move", "result", "role", "seat", "target"]);
            // a card may only be named if it was turned face up; a returned one must stay secret
            if (f.event.move >= E.CARD && f.event.move < E.EV_RETURN) expect(f.event.lost).toContainEqual({ seat: f.event.seat, role: f.event.move - E.CARD });
          }
        }
      });
    }
  });

  it("never asks which card to lose when both are the same", () => {
    let twins = 0;
    for (let k = 0; k < 60; k++) finish(2 + (k % 3), (g, frames) => {
      const v = view(g);
      if (g.status === "playing" && v.phase === E.P_LOSE) expect(new Set(v.hand).size).toBe(2);
      for (const { event: e, view: w } of frames.slice(1)) if (e!.seat === v.you && e!.move >= E.CARD && e!.move < E.EV_RETURN && e!.lost.length && w.hand[0] === e!.lost[0].role) twins++;
    });
    expect(twins, "times it came up").toBeGreaterThan(0); // and the card is still lost, in plain sight
  });

  it("refuses illegal moves and moves after the end", () => {
    const { game } = start(2);
    const illegal = Array.from({ length: E.N_ACTIONS }, (_, a) => a).find((a) => !view(game).legal.includes(a))!;
    expect(() => play(game, [illegal])).toThrow("not allowed");
    expect(() => play(finish(2), [0])).toThrow("over");
  });

  it("does not change the saved game it was given", () => {
    const { game } = start(3);
    const before = JSON.stringify(game);
    play(game, [pick(view(game).legal)]);
    expect(JSON.stringify(game)).toBe(before);
  });

  it("gives the same answer from a saved copy, so a game can be resumed", () => {
    const { game } = start(3);
    expect(view(JSON.parse(JSON.stringify(game)))).toEqual(view(game));
  });

  it("reports both cards when a pair is lost in one move", () => {
    // You assassinate, the bot bluffs the Contessa with two Dukes, and you call it.
    const { game } = start(2), you = game.human, bot = 1 - you, st = [...game.state];
    for (let r = 0; r < 5; r++) for (const s of [0, 1]) st[E.HAND + 5 * s + r] = st[E.LOST + 5 * s + r] = 0;
    for (let r = 0; r < 5; r++) st[E.DECK + r] = 3;
    st[E.HAND + 5 * bot + E.DUKE] = 2; st[E.DECK + E.DUKE] = 1;
    st[E.HAND + 5 * you + E.ASSASSIN] = 1; st[E.DECK + E.ASSASSIN] = 2;
    st[E.HAND + 5 * you + E.CAPTAIN] = 1; st[E.DECK + E.CAPTAIN] = 2;
    Object.assign(st, { [E.PHASE]: E.P_CHALLENGE_BLOCK, [E.CUR]: you, [E.TO_ACT]: you, [E.ACT]: E.K_ASSASSINATE, [E.TARGET]: bot, [E.BLOCKER]: bot, [E.BLOCK_ROLE]: E.CONTESSA });
    const { game: end, frames } = play({ ...game, state: st, status: "playing" }, [E.CHALLENGE]);
    expect(end.status).toBe("won");
    const last = frames.at(-1)!; // the bot picks the card for the lie, and the assassin takes the other
    expect(last.view.players[bot].lost).toEqual([E.DUKE, E.DUKE]);
    expect(last.event!.lost).toEqual([{ seat: bot, role: E.DUKE }, { seat: bot, role: E.DUKE }]);
  });

  it("ends on the hand that proved the claim, not on a card drawn afterwards", () => {
    // The bot has a Duke and a Contessa, blocks with the Contessa, and your challenge costs you your last card.
    for (let k = 0; k < 20; k++) {
      const { game } = start(2), you = game.human, bot = 1 - you, st = [...game.state];
      for (let r = 0; r < 5; r++) for (const s of [0, 1]) st[E.HAND + 5 * s + r] = st[E.LOST + 5 * s + r] = 0;
      Object.assign(st, Object.fromEntries([2, 3, 2, 3, 1].map((n, r) => [E.DECK + r, n])));
      st[E.HAND + 5 * bot + E.DUKE] = st[E.HAND + 5 * bot + E.CONTESSA] = st[E.HAND + 5 * you + E.CAPTAIN] = st[E.LOST + 5 * you + E.CONTESSA] = 1;
      Object.assign(st, { [E.PHASE]: E.P_CHALLENGE_BLOCK, [E.CUR]: you, [E.TO_ACT]: you, [E.ACT]: E.K_ASSASSINATE, [E.TARGET]: bot, [E.BLOCKER]: bot, [E.BLOCK_ROLE]: E.CONTESSA });
      const { game: end, frames } = play({ ...game, state: st, status: "playing" }, [E.CHALLENGE]);
      expect(end.status).toBe("lost");
      expect(frames.at(-1)!.view.revealed).toEqual([{ seat: Math.min(bot, you), cards: bot < you ? [E.DUKE, E.CONTESSA] : [] }, { seat: Math.max(bot, you), cards: bot < you ? [] : [E.DUKE, E.CONTESSA] }]);
    }
  });

  it("shows a bot the same thing whatever cards you hold", () => {
    let changed = 0;
    for (const seats of [2, 3, 4]) for (let k = 0; k < 8; k++) finish(seats, (g) => {
      const st = Int16Array.from(g.state), other = st.slice(), you = g.human;
      let n = E.influence(st, you);
      for (let r = 0; r < 5; r++) { other[E.DECK + r] += other[E.HAND + 5 * you + r]; other[E.HAND + 5 * you + r] = 0; }
      while (n) { const r = Math.floor(Math.random() * 5); if (other[E.DECK + r]) { other[E.DECK + r]--; other[E.HAND + 5 * you + r]++; n--; } }
      if (String(st) !== String(other)) changed++;
      for (let s = 0; s < seats; s++) if (s !== you) expect(E.observe(other, s)).toEqual(E.observe(st, s));
    });
    expect(changed).toBeGreaterThan(50);
  });

  describe("when a bot goes after you", () => {
    /** The bot has just used `kind` on you, and it is your turn to answer. */
    const attacked = (kind: number): Saved => {
      const { game } = start(2), you = game.human, bot = 1 - you, st = [...game.state];
      for (let r = 0; r < 5; r++) for (const s of [0, 1]) st[E.HAND + 5 * s + r] = st[E.LOST + 5 * s + r] = 0;
      Object.assign(st, Object.fromEntries([2, 2, 1, 3, 3].map((n, r) => [E.DECK + r, n])));
      st[E.HAND + 5 * you + E.DUKE] = st[E.HAND + 5 * you + E.CAPTAIN] = st[E.HAND + 5 * bot + E.CAPTAIN] = st[E.HAND + 5 * bot + E.ASSASSIN] = 1;
      Object.assign(st, { [E.COINS + you]: 4, [E.COINS + bot]: 0, [E.PHASE]: E.P_CHALLENGE, [E.CUR]: bot, [E.TO_ACT]: you, [E.ACT]: kind, [E.TARGET]: you, [E.BLOCKER]: -1, [E.BLOCK_ROLE]: -1 });
      return { ...game, state: st, status: "playing", log: [], moves: [] };
    };

    it("offers the blocks together with the challenge, to the target only", () => {
      const steal = view(attacked(E.K_STEAL)), kill = view(attacked(E.K_ASSASSINATE));
      expect(blocksAhead(steal, steal.you)).toEqual([E.BLOCK_CAPTAIN, E.BLOCK_AMBASSADOR]);
      expect(blocksAhead(kill, kill.you)).toEqual([E.BLOCK_CONTESSA]);
      expect(blocksAhead(steal, 1 - steal.you)).toEqual([]);
      expect(blocksAhead({ ...steal, phase: E.P_BLOCK }, steal.you)).toEqual([]);
      expect(blocksAhead({ ...steal, pending: { kind: E.K_TAX, target: null } }, steal.you)).toEqual([]);
    });

    it("lets you block in one go", () => {
      const { game } = play(attacked(E.K_STEAL), [E.PASS, E.BLOCK_CAPTAIN]);
      expect(game.log.slice(0, 2).map((e) => [e.seat, e.move])).toEqual([[game.human, E.PASS], [game.human, E.BLOCK_CAPTAIN]]);
    });

    it("lets you allow it in one go, without asking again", () => {
      const g = attacked(E.K_STEAL), { game, frames } = play(g, [E.PASS, E.PASS]);
      expect(game.moves.slice(0, 2)).toEqual([E.PASS, E.PASS]);
      expect(frames[1].view.players[g.human].coins).toBe(2);
    });

    it("refuses a block that doesn't fit the action", () => {
      expect(() => play(attacked(E.K_STEAL), [E.PASS, E.BLOCK_CONTESSA])).toThrow("not allowed");
      expect(() => play(attacked(E.K_ASSASSINATE), [E.PASS, E.BLOCK_CAPTAIN])).toThrow("not allowed");
    });

    /** Three players: the bot before you steals from you, you answer first, and then the third player speaks. */
    const threeWay = (honest: boolean): { g: Saved; thief: number } => {
      const { game } = start(3), you = game.human, thief = (you + 2) % 3, third = (you + 1) % 3, st = [...game.state];
      for (let r = 0; r < 5; r++) for (const s of [0, 1, 2]) st[E.HAND + 5 * s + r] = st[E.LOST + 5 * s + r] = 0;
      st[E.HAND + 5 * thief + (honest ? E.CAPTAIN : E.DUKE)] = st[E.HAND + 5 * thief + E.ASSASSIN] = 1;
      st[E.HAND + 5 * you + E.DUKE] = st[E.HAND + 5 * you + E.CONTESSA] = st[E.HAND + 5 * third + E.AMBASSADOR] = st[E.HAND + 5 * third + E.CONTESSA] = 1;
      for (let r = 0; r < 5; r++) st[E.DECK + r] = 3 - [0, 1, 2].reduce((n, s) => n + st[E.HAND + 5 * s + r], 0);
      Object.assign(st, { [E.PHASE]: E.P_CHALLENGE, [E.CUR]: thief, [E.TO_ACT]: you, [E.ACT]: E.K_STEAL, [E.TARGET]: you, [E.BLOCKER]: -1, [E.BLOCK_ROLE]: -1 });
      return { g: { ...game, state: st, status: "playing", log: [], moves: [] }, thief };
    };
    const yours = (g: Saved) => g.log.filter((e) => e.seat === g.human).map((e) => e.move);

    it("asks again if someone else's challenge proves the card after you allowed it", () => {
      const { g, thief } = threeWay(true);
      dice.last = true;
      const { game } = play(g, [E.PASS, E.PASS]), v = view(game);
      expect(game.log[1]).toMatchObject({ move: E.CHALLENGE, against: thief, result: 1 });
      expect([v.phase, v.toAct, yours(game)]).toEqual([E.P_BLOCK, v.you, [E.PASS]]);
    });

    it("still blocks if someone else's challenge proves the card", () => {
      const { g } = threeWay(true);
      dice.last = true;
      expect(yours(play(g, [E.PASS, E.BLOCK_CAPTAIN]).game).slice(0, 2)).toEqual([E.PASS, E.BLOCK_CAPTAIN]);
    });

    it("drops your block if someone else catches the bluff first", () => {
      const { g, thief } = threeWay(false);
      dice.last = true;
      const { game } = play(g, [E.PASS, E.BLOCK_CAPTAIN]), v = view(game);
      expect(game.log[1]).toMatchObject({ move: E.CHALLENGE, against: thief, result: 2 });
      expect(yours(game)).toEqual([E.PASS]);
      expect([v.current, v.toAct, v.phase]).toEqual([v.you, v.you, E.P_ACTION]);
    });
  });

  it("deals you a random seat", () => {
    expect(new Set(Array.from({ length: 40 }, () => start(4).game.human)).size).toBe(4);
  });
});
