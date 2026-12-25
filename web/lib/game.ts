/** One person against 1-3 bots. Runs on the server only: a saved game holds everybody's cards. */
import { createHash, randomBytes, randomInt } from "node:crypto";
import { readFileSync } from "node:fs";
import { join } from "node:path";
import { blocksAhead } from "./blocks";
import * as E from "./engine";
import { Net } from "./net";
import type { Event, Frame, Status, View } from "./types";

export type Saved = {
  seats: number;
  human: number;
  bot: string; // which weights are playing
  seed: string;
  dice: string; // where the deck's random stream has got to
  state: number[];
  memory: string; // every bot's memory of the game so far
  moves: number[]; // private: together with the seed they give away every card
  log: Event[]; // what everyone at the table saw
  status: Status;
};

const MODELS = join(process.cwd(), "models");
const loaded = new Map<string, { net: Net; id: string }>();

/** 1v1 and bigger tables have their own bot. */
function botFor(seats: number) {
  const name = seats === 2 ? "solo" : "table";
  if (!loaded.has(name)) {
    const id = `${name}-${createHash("sha256").update(readFileSync(join(MODELS, `${name}.bin`))).digest("hex").slice(0, 8)}`;
    loaded.set(name, { net: new Net(MODELS, name), id });
  }
  return loaded.get(name)!;
}

const nullable = (x: number) => (x < 0 ? null : x);
const cardsOf = (st: E.State, base: number, p: number) =>
  Array.from({ length: 5 }, (_, r) => Array<number>(st[base + 5 * p + r]).fill(r)).flat();

function look(st: E.State, you: number): View {
  const over = st[E.PHASE] === E.P_OVER, seats = Array.from({ length: st[E.N] }, (_, s) => s);
  const mine = !over && st[E.TO_ACT] === you;
  return {
    seats: st[E.N], you, over,
    phase: st[E.PHASE], turn: st[E.TURN], current: st[E.CUR], toAct: st[E.TO_ACT],
    pending: st[E.ACT] < 0 ? null : { kind: st[E.ACT], target: nullable(st[E.TARGET]) },
    block: st[E.BLOCKER] < 0 ? null : { seat: st[E.BLOCKER], role: st[E.BLOCK_ROLE] },
    players: seats.map((s) => ({ seat: s, coins: st[E.COINS + s], cards: E.influence(st, s), lost: cardsOf(st, E.LOST, s) })),
    hand: cardsOf(st, E.HAND, you),
    legal: mine ? Array.from(E.legalMask(st).keys()).filter((a) => E.legalMask(st)[a]) : [],
    winner: nullable(st[E.WINNER]),
    revealed: over ? seats.map((s) => ({ seat: s, cards: cardsOf(st, E.HAND, s) })) : null,
  };
}

export const view = (g: Saved): View => look(Int16Array.from(g.state), g.human);

/** Describe the move just made, using only what the table saw. */
function describe(before: E.State, after: E.State): Event {
  const seat = after[E.EV_ACTOR], move = after[E.EV_ACTION], n = after[E.N];
  const targeted = move >= E.STEAL && move < E.PASS;
  let role: number | null = null, against: number | null = null;
  if (move < E.PASS) role = nullable(E.claimedRole(move < E.STEAL ? move : E.K_STEAL + Math.floor((move - E.STEAL) / 3)));
  else if (move === E.CHALLENGE) {
    role = after[E.EV_ROLE];
    against = before[E.PHASE] === E.P_CHALLENGE ? before[E.CUR] : before[E.BLOCKER];
  } else if (move >= E.BLOCK_DUKE && move <= E.BLOCK_CONTESSA) role = [E.DUKE, E.CAPTAIN, E.AMBASSADOR, E.CONTESSA][move - E.BLOCK_DUKE];
  const lost: Event["lost"] = [];
  for (let s = 0; s < n; s++) for (let r = 0; r < 5; r++) for (let k = before[E.LOST + 5 * s + r]; k < after[E.LOST + 5 * s + r]; k++) lost.push({ seat: s, role: r }); // twice for a pair
  return { seat, move, role, against, lost, target: targeted ? (seat + ((move - E.STEAL) % 3) + 1) % n : null, result: after[E.EV_RESULT] as 0 | 1 | 2 };
}

/** A game being played, with the bots' memories unpacked. */
class Table {
  private net: Net;
  private st: E.State;
  private dice: E.Rng;
  private bots: number[];
  private memory: Float32Array[];
  private feats: Float32Array[] = [];
  readonly frames: Frame[] = [];

  constructor(private g: Saved) {
    this.net = botFor(g.seats).net;
    this.st = Int16Array.from(g.state);
    this.dice = { x: BigInt(g.dice) };
    this.bots = Array.from({ length: g.seats }, (_, s) => s).filter((s) => s !== g.human);
    const raw = Buffer.from(g.memory, "base64"), H = this.net.hidden;
    const all = new Float32Array(raw.buffer.slice(raw.byteOffset, raw.byteOffset + raw.byteLength));
    this.memory = this.bots.map((_, i) => (all.length ? all.slice(i * H, (i + 1) * H) : new Float32Array(H)));
  }

  /** Every bot takes in what just happened, whether or not it is asked anything. */
  watch() {
    this.bots.forEach((s, i) => {
      const r = this.net.step(E.observe(this.st, s), this.memory[i]);
      this.memory[i] = r.h;
      this.feats[i] = r.feats;
    });
  }

  apply(a: number) {
    const before = this.st.slice();
    E.step(this.st, this.dice, a);
    const event = describe(before, this.st);
    this.g.moves.push(a);
    this.g.log.push(event);
    this.frames.push({ event, view: look(this.over && event.result === 1 ? this.beforeSwap(before, event.against!) : this.st, this.g.human) });
    if (!this.over) this.watch();
  }

  /** The rules swap a proven card even when that ends the game, but the cards to show then are the ones that won it. */
  private beforeSwap(before: E.State, seat: number) {
    const st = this.st.slice(), at = E.HAND + 5 * seat;
    st.set(before.subarray(at, at + 5), at);
    return st;
  }

  get over() { return this.st[E.PHASE] === E.P_OVER; }
  get yours() { return !this.over && this.st[E.TO_ACT] === this.g.human; }
  legal(a: number) { return this.yours && E.legalMask(this.st)[a] === 1; }

  /** The card you must lose when both of yours are the same: there is nothing to ask. */
  private get forced() {
    if (!this.yours || this.st[E.PHASE] !== E.P_LOSE) return -1;
    const mask = E.legalMask(this.st), a = mask.indexOf(1);
    return mask.indexOf(1, a + 1) < 0 ? a : -1;
  }

  /** Bots draw their moves at random from their learned chances: that is what makes their bluffs work. */
  letBotsPlay() {
    while (!this.over) {
      if (this.forced >= 0) { this.apply(this.forced); continue; }
      if (this.yours) return;
      const p = this.net.probabilities(this.feats[this.bots.indexOf(this.st[E.TO_ACT])], E.legalMask(this.st));
      let u = randomInt(2 ** 47) / 2 ** 47, pick = -1;
      for (let a = 0; a < p.length; a++) if (p[a] > 0) { pick = a; u -= p[a]; if (u < 0) break; }
      this.apply(pick);
    }
  }

  save(): Saved {
    const all = new Float32Array(this.bots.length * this.net.hidden);
    this.memory.forEach((m, i) => all.set(m, i * this.net.hidden));
    const winner = this.st[E.WINNER];
    return {
      ...this.g, state: Array.from(this.st), dice: String(this.dice.x), memory: Buffer.from(all.buffer).toString("base64"),
      status: !this.over ? "playing" : winner < 0 ? "drawn" : winner === this.g.human ? "won" : "lost",
    };
  }
}

const copy = (g: Saved): Saved => ({ ...g, moves: [...g.moves], log: [...g.log] });

export function start(seats: number): { game: Saved; frames: Frame[] } {
  const seed = randomBytes(8).readBigUInt64LE(), dice = { x: seed }, st = E.reset(dice, seats);
  const table = new Table({
    seats, human: randomInt(seats), bot: botFor(seats).id, seed: String(seed), dice: String(dice.x),
    state: Array.from(st), memory: "", moves: [], log: [], status: "playing",
  });
  const dealt = { event: null, view: view(table.save()) };
  table.watch();
  table.letBotsPlay();
  return { game: table.save(), frames: [dealt, ...table.frames] };
}

/**
 * Make the person's move, then let the bots answer. Two moves at once are the cards going back after an exchange,
 * or an answer to an attack: not challenging it, and then blocking or allowing it.
 */
export function play(saved: Saved, moves: number[]): { game: Saved; frames: Frame[] } {
  if (saved.status !== "playing") throw new Error("This game is over");
  const table = new Table(copy(saved)), now = view(saved), blocks = blocksAhead(now, now.toAct);
  if (moves.length === 2 && moves[0] === E.PASS && now.toAct === now.you && blocks.length) {
    const then = moves[1];
    if (then !== E.PASS && !blocks.includes(then)) throw new Error("That move is not allowed right now");
    table.apply(E.PASS);
    table.letBotsPlay(); // someone else may still challenge
    const v = table.frames.at(-1)!.view, open = v.turn === now.turn && v.phase === E.P_BLOCK && table.yours;
    const proven = table.frames.some((f) => f.event!.move === E.CHALLENGE); // news since you allowed it, so ask again
    if (open && (then !== E.PASS || !proven)) table.apply(then);
  } else for (const a of moves) {
    if (!table.legal(a)) throw new Error("That move is not allowed right now");
    table.apply(a);
  }
  table.letBotsPlay();
  return { game: table.save(), frames: table.frames };
}
