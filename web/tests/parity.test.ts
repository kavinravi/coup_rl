import { readFileSync } from "node:fs";
import { join } from "node:path";
import { describe, expect, it } from "vitest";
import * as E from "../lib/engine";
import { Net } from "../lib/net";

const root = join(import.meta.dirname, "..");
const load = (f: string) => JSON.parse(readFileSync(process.env.FIXTURES ? join(process.env.FIXTURES, f) : join(root, "tests/fixtures", f), "utf8"));

function fnv(...arrays: ArrayLike<number>[]) {
  let h = 2166136261;
  for (const x of arrays) for (let i = 0; i < x.length; i++) h = Math.imul(h ^ (x[i] & 0xffff), 16777619) >>> 0;
  return h >>> 0;
}

describe("the rules match the Python engine the bot was trained on", () => {
  const games = load("rules.json") as { n: number; seed: string; moves: number[]; hashes: number[] }[];
  it.each([2, 3, 4])("every position, legal move and player's view with %i players", (n) => {
    let moves = 0;
    for (const g of games.filter((g) => g.n === n)) {
      const rng = { x: BigInt(g.seed) }, st = E.reset(rng, n);
      for (let t = 0; t <= g.moves.length; t++) {
        const over = st[E.PHASE] === E.P_OVER, mask = E.legalMask(st);
        const views = Array.from({ length: n }, (_, p) => E.observe(st, p));
        if (fnv(st, over ? [] : mask, ...views) !== g.hashes[t]) throw new Error(`game ${g.seed} differs after move ${t}: ${g.moves.slice(0, t)}`);
        if (t === g.moves.length) { expect(over).toBe(true); break; }
        expect(mask[g.moves[t]]).toBe(1);
        E.step(st, rng, g.moves[t]);
        moves++;
      }
    }
    expect(moves).toBeGreaterThan(500);
  });
});

describe("the bot thinks the same as in Python", () => {
  const bots = load("bots.json") as Record<string, { n: number; seed: string; moves: number[]; probs: Record<string, number>[] }[]>;
  it.each(["solo", "table"])("%s: chance of every move, all game long", (name) => {
    const net = new Net(join(root, "models"), name);
    let worst = 0;
    for (const g of bots[name]) {
      const rng = { x: BigInt(g.seed) }, st = E.reset(rng, g.n);
      const memory: Float32Array[] = Array.from({ length: g.n }, () => new Float32Array(net.hidden));
      g.moves.forEach((move, t) => {
        let p: Float64Array = new Float64Array();
        for (let s = 0; s < g.n; s++) {
          const r = net.step(E.observe(st, s), memory[s]);
          memory[s] = r.h;
          if (s === st[E.TO_ACT]) p = net.probabilities(r.feats, E.legalMask(st));
        }
        for (const [a, q] of Object.entries(g.probs[t])) worst = Math.max(worst, Math.abs(p[+a] - q));
        E.step(st, rng, move);
      });
      expect(st[E.PHASE]).toBe(E.P_OVER);
    }
    expect(worst).toBeLessThan(1e-3);
    console.log(name, "largest difference in any probability:", worst);
  });
});
