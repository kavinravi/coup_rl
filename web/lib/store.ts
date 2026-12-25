/** Players and their games. */
import type { Db, Row } from "./db";
import { play, start, view, type Saved } from "./game";
import type { Event, Frame, GameReply, Profile, SignIn } from "./types";

/** Something the person can fix; the message is shown as is. */
export class Problem extends Error {
  constructor(message: string, readonly code = 400) { super(message); }
}

const UUID = /^[0-9a-f]{8}(-[0-9a-f]{4}){3}-[0-9a-f]{12}$/i;
/** Characters nobody can see. Emoji and some scripts need the last three, so a name keeps those, but they never tell two names apart. */
const HIDDEN = /(?![\u200c\u200d\ufe0f])[\p{C}\p{Default_Ignorable_Code_Point}\u2800]/gu, JOINERS = /[\u200c\u200d\ufe0f]/g;
const tidy = (name: string) => name.normalize("NFKC").replace(/\s+/g, " ").replace(HIDDEN, "").replace(/ +/g, " ").trim();
const key = (name: string) => tidy(tidy(name).replace(JOINERS, "")).toLowerCase();

/**
 * Names differing only in case or spacing are the same entry. If the name exists, we say so and ask:
 * "that's me" (confirm) joins it, and a different person picks another name.
 */
export async function signIn(db: Db, raw: unknown, confirm = false): Promise<SignIn> {
  const name = typeof raw === "string" ? tidy(raw) : "";
  if (!key(name)) throw new Problem("Enter a name to play");
  if (name.length > 24) throw new Problem("Names can be up to 24 characters");
  const [made] = await db.query("insert into players (name, name_key) values ($1, $2) on conflict (name_key) do nothing returning id, name", [name, key(name)]);
  if (made) return { status: "ok", player: made as { id: string; name: string } };
  const [p] = await db.query("select id, name from players where name_key = $1", [key(name)]) as { id: string; name: string }[];
  if (confirm) return { status: "ok", player: p };
  let k = 2;
  while ((await db.query("select 1 from players where name_key = $1", [key(`${p.name} ${k}`)])).length) k++;
  return { status: "taken", name: p.name, suggestion: `${p.name} ${k}` };
}

export async function profile(db: Db, player: string): Promise<Profile> {
  if (!UUID.test(player ?? "")) throw new Problem("Sign in again", 401);
  const [p] = await db.query("select id, name from players where id = $1", [player]);
  if (!p) throw new Problem("Sign in again", 401);
  const [open] = await db.query("select id from games where player_id = $1 and status = 'playing'", [player]);
  return { player: p as Profile["player"], active: (open?.id as string) ?? null };
}

const unpack = (r: Row): Saved => ({
  seats: r.seats as number, human: r.human as number, bot: r.bot as string, seed: r.seed as string, dice: r.dice as string,
  state: r.state as number[], memory: r.memory as string, moves: r.moves as number[], log: r.log as Event[], status: r.status as Saved["status"],
});
const reply = (id: string, version: number, g: Saved, frames: Frame[]): GameReply => ({ id, version, status: g.status, view: frames.at(-1)!.view, frames, log: g.log });

/** `leave` names the open game this one replaces. If that isn't the open one any more, another click or tab got there first. */
export async function newGame(db: Db, player: string, seats: unknown, leave: unknown = null): Promise<GameReply> {
  if (seats !== 2 && seats !== 3 && seats !== 4) throw new Problem("Choose 2, 3 or 4 players");
  const { active } = await profile(db, player);
  if (active) {
    if (leave !== active) throw new Problem("You already have a game in progress", 409);
    await db.query("delete from games where id = $1 and version = 0 and status = 'playing'", [active]); // never played a move
    await db.query("update games set status = 'left', updated_at = now() where id = $1 and status = 'playing'", [active]);
  }
  const { game: g, frames } = start(seats);
  const [row] = await db.query(
    `insert into games (player_id, seats, human, bot, status, seed, dice, state, memory, moves, log)
     values ($1, $2, $3, $4, $5, $6, $7, $8::jsonb, $9, $10::jsonb, $11::jsonb) on conflict do nothing returning id`,
    [player, g.seats, g.human, g.bot, g.status, g.seed, g.dice, JSON.stringify(g.state), g.memory, JSON.stringify(g.moves), JSON.stringify(g.log)]);
  if (!row) throw new Problem("You already have a game in progress", 409);
  return reply(row.id as string, 0, g, frames);
}

async function fetch(db: Db, player: string, id: string) {
  const [r] = UUID.test(id) && UUID.test(player) ? await db.query("select * from games where id = $1 and player_id = $2", [id, player]) : [];
  if (!r) throw new Problem("Game not found", 404);
  return { g: unpack(r), version: r.version as number };
}

export async function game(db: Db, player: string, id: string): Promise<GameReply> {
  const { g, version } = await fetch(db, player, id);
  return reply(id, version, g, [{ event: null, view: view(g) }]);
}

export async function move(db: Db, player: string, id: string, version: unknown, moves: unknown): Promise<GameReply> {
  const now = await fetch(db, player, id);
  if (now.g.status !== "playing") throw new Problem("This game is over", 409);
  if (now.version !== version) throw new Problem("That move was already made", 409);
  if (!Array.isArray(moves) || !moves.length || moves.length > 2 || !moves.every(Number.isInteger)) throw new Problem("Choose a move");
  let next: ReturnType<typeof play>;
  try { next = play(now.g, moves); } catch (e) { throw new Problem((e as Error).message); }
  const g = next.game;
  const saved = await db.query(
    `update games set status = $3, version = version + 1, dice = $4, state = $5::jsonb, memory = $6, moves = $7::jsonb, log = $8::jsonb, updated_at = now()
     where id = $1 and version = $2 and status = 'playing' returning id`,
    [id, version, g.status, g.dice, JSON.stringify(g.state), g.memory, JSON.stringify(g.moves), JSON.stringify(g.log)]);
  if (!saved.length) throw new Problem("That move was already made", 409);
  return reply(id, now.version + 1, g, next.frames);
}
