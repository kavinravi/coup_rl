import { readdirSync, readFileSync } from "node:fs";
import { beforeEach, describe, expect, it } from "vitest";
import { memoryDb, type Db } from "../lib/db";
import * as E from "../lib/engine";
import { scores } from "../lib/scores";
import * as S from "../lib/store";

let db: Db;
beforeEach(async () => { db = await memoryDb(); });

async function join(name: string) {
  const r = await S.signIn(db, name);
  if (r.status !== "ok") throw new Error("name is taken");
  return r.player;
}

async function playOut(player: string, seats: number) {
  let g = await S.newGame(db, player, seats);
  while (!g.view.over) g = await S.move(db, player, g.id, g.version, [g.view.legal[Math.floor(Math.random() * g.view.legal.length)]]);
  return g;
}

describe("signing in", () => {
  it("treats Zach, zach and '  ZACH ' as one name and asks before merging", async () => {
    const zach = await join("Zach");
    for (const name of ["zach", "  ZACH ", "Ｚach"]) {
      const r = await S.signIn(db, name);
      expect(r).toEqual({ status: "taken", name: "Zach", suggestion: "Zach 2" });
      expect(JSON.stringify(r)).not.toContain(zach.id);
      expect(await S.signIn(db, name, true)).toMatchObject({ status: "ok", player: { id: zach.id, name: "Zach" } });
    }
  });

  it("keeps two different Zachs apart once the second picks another name", async () => {
    const a = await join("Zach"), b = await join("Zach B");
    expect(a.id).not.toBe(b.id);
  });

  it("suggests a free name for the second Zach", async () => {
    await join("Zach"); await join("zach 2");
    expect(await S.signIn(db, "ZACH")).toMatchObject({ suggestion: "Zach 3" });
  });

  it("tidies names and rejects empty or very long ones", async () => {
    expect((await join("  Ana   Maria ")).name).toBe("Ana Maria");
    await expect(S.signIn(db, "   ")).rejects.toThrow("Enter a name");
    await expect(S.signIn(db, "x".repeat(25))).rejects.toThrow("24");
  });

  it("only takes text for a name", async () => {
    for (const name of [undefined, null, 7, true, ["Zach"], { a: 1 }]) await expect(S.signIn(db, name), JSON.stringify(name)).rejects.toThrow("Enter a name");
  });

  it("refuses names nobody could see", async () => {
    for (const name of ["\u200b", "\u200d", "\u3164", "\u2800", "\ufe0f", "\u0000", "\u0007\u001b", "\ud83d"]) await expect(S.signIn(db, name), JSON.stringify(name)).rejects.toThrow("Enter a name");
  });

  it("ignores hidden characters, so nobody can pass for somebody else", async () => {
    await join("Zed");
    for (const name of ["Ze\u200bd", "\u200fZed", "Z\u00aded", "Zed\u0000", "Ze\u200dd", " \u00a0Zed"]) expect(await S.signIn(db, name), JSON.stringify(name)).toMatchObject({ status: "taken", name: "Zed" });
    expect((await join("A\u0000n\u200ba")).name).toBe("Ana");
  });

  it("keeps emoji and accents whole", async () => {
    for (const name of ["👩‍👩‍👧 Mo", "❤️ Li", "Zoë", "李小龙", "محمد"]) expect((await join(name)).name).toBe(name);
  });

  it("survives two people taking a new name at the same moment", async () => {
    const r = await Promise.all([S.signIn(db, "Mia"), S.signIn(db, "mia")]);
    expect(r.map((x) => x.status).sort()).toEqual(["ok", "taken"]);
  });
});

describe("scores", () => {
  it("counts each finished game once, by table size", async () => {
    const p = await join("Zach");
    let won = 0;
    for (const seats of [2, 2, 3, 4]) won += +((await playOut(p.id, seats)).status === "won");
    const [row] = await scores(db);
    expect(row).toMatchObject({ name: "Zach", games: 4, wins: won });
    expect(row.seats.map((x) => [x.seats, x.games])).toEqual([[2, 2], [3, 1], [4, 1]]);
    expect(row.seats.reduce((n, x) => n + x.wins, 0)).toBe(won);
  });

  it("adds games from both spellings to one entry", async () => {
    const p = await join("Zach");
    await playOut(p.id, 2);
    const again = await S.signIn(db, "zach", true);
    await playOut(again.status === "ok" ? again.player.id : "", 2);
    expect(await scores(db)).toMatchObject([{ name: "Zach", games: 2 }]);
  });

  it("counts walking away from a game as a loss, but not a game you never played a move in", async () => {
    const p = await join("Zach");
    await S.newGame(db, p.id, 2);
    await expect(S.newGame(db, p.id, 3)).rejects.toThrow("already");
    const g = await S.newGame(db, p.id, 3, (await S.profile(db, p.id)).active);
    expect(await scores(db)).toEqual([]);
    await S.move(db, p.id, g.id, g.version, [g.view.legal[0]]);
    const now = await S.profile(db, p.id);
    if (now.active) await S.newGame(db, p.id, 2, now.active);
    expect(await scores(db)).toMatchObject([{ games: 1, seats: [{ seats: 3, games: 1 }] }]);
  });

  it("never reach the browser", async () => {
    const p = await join("Zach");
    await playOut(p.id, 2);
    expect(await S.profile(db, p.id)).toEqual({ player: { id: p.id, name: "Zach" }, active: null });
    expect(await S.signIn(db, "zach")).toEqual({ status: "taken", name: "Zach", suggestion: "Zach 2" });
    expect(readdirSync("app/api").sort()).toEqual(["games", "players"]);
    for (const f of readdirSync("app", { recursive: true, encoding: "utf8" }).filter((f) => /\.tsx?$/.test(f))) expect(readFileSync(`app/${f}`, "utf8"), f).not.toMatch(/scores/);
  });
});

describe("playing", () => {
  it("resumes where you left off", async () => {
    const p = await join("Zach"), g = await S.newGame(db, p.id, 3);
    expect((await S.profile(db, p.id)).active).toBe(g.id);
    const back = await S.game(db, p.id, g.id);
    expect(back.view).toEqual(g.view);
    expect(back.log.length).toBe(g.frames.filter((f) => f.event).length);
  });

  it("applies a double click only once", async () => {
    const p = await join("Zach"), g = await S.newGame(db, p.id, 2), a = [g.view.legal[0]];
    const r = await Promise.allSettled([S.move(db, p.id, g.id, g.version, a), S.move(db, p.id, g.id, g.version, a)]);
    expect(r.map((x) => x.status).sort()).toEqual(["fulfilled", "rejected"]);
  });

  it("starts one game however many times you ask, and shows you the one that is open", async () => {
    const p = await join("Zach"), old = await S.newGame(db, p.id, 2);
    const r = await Promise.allSettled(Array.from({ length: 6 }, () => S.newGame(db, p.id, 3, old.id)));
    const made = r.filter((x) => x.status === "fulfilled");
    expect(made.length).toBe(1);
    expect((await S.profile(db, p.id)).active).toBe(made[0].value.id);
    await expect(S.newGame(db, p.id, 3, old.id)).rejects.toMatchObject({ code: 409 }); // from a tab that hasn't noticed
    expect((await S.profile(db, p.id)).active).toBe(made[0].value.id);
  });

  it("says so when the game was replaced by a newer one", async () => {
    const p = await join("Zach");
    let g = await S.newGame(db, p.id, 4);
    while (!g.version) g = await S.move(db, p.id, g.id, g.version, [g.view.legal[0]]);
    if (g.status !== "playing") return;
    await S.newGame(db, p.id, 2, g.id);
    await expect(S.move(db, p.id, g.id, g.version, [g.view.legal[0]])).rejects.toMatchObject({ code: 409 });
    expect((await S.game(db, p.id, g.id)).status).toBe("left");
  });

  it("only takes whole numbers for moves", async () => {
    const p = await join("Zach"), g = await S.newGame(db, p.id, 2), a = g.view.legal[0];
    for (const moves of [undefined, null, "13", a, [], [String(a)], [[a]], [null], [a + 0.5], [a, a, a]]) await expect(S.move(db, p.id, g.id, g.version, moves), JSON.stringify(moves)).rejects.toThrow("Choose a move");
    await expect(S.move(db, p.id, g.id, String(g.version), [a])).rejects.toMatchObject({ code: 409 });
  });

  it("does not let you touch someone else's game", async () => {
    const a = await join("Ana"), b = await join("Ben"), g = await S.newGame(db, a.id, 2);
    await expect(S.game(db, b.id, g.id)).rejects.toThrow("not found");
    await expect(S.move(db, b.id, g.id, g.version, [g.view.legal[0]])).rejects.toThrow("not found");
  });

  it("only seats 2 to 4", async () => {
    const p = await join("Zach");
    for (const n of [1, 5, 2.5, NaN, "3", [3], null, undefined, { a: 1 }]) await expect(S.newGame(db, p.id, n)).rejects.toThrow("2, 3 or 4");
  });

  it("stores the moves and which bot was playing", async () => {
    const p = await join("Zach"), g = await playOut(p.id, 3);
    const [row] = await db.query("select moves, seed, bot, seats, human from games where id = $1", [g.id]);
    expect(row.bot).toMatch(/^table-/);
    expect((row.moves as number[]).length).toBeGreaterThan(3);
  });

  it.each([2, 3, 4])("keeps enough to rebuild a %i player game exactly from its seed and moves", async (seats) => {
    const p = await join("Zach"), g = await playOut(p.id, seats);
    const [row] = await db.query("select moves, seed, state from games where id = $1", [g.id]);
    const rng = { x: BigInt(row.seed as string) }, st = E.reset(rng, seats);
    for (const a of row.moves as number[]) {
      expect(E.legalMask(st)[a]).toBe(1);
      E.step(st, rng, a);
    }
    expect(Array.from(st)).toEqual(row.state);
    expect(st[E.PHASE]).toBe(E.P_OVER);
  });
});
