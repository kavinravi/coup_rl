/** Postgres. Neon when DATABASE_URL is set; otherwise a real Postgres inside this process, for development and tests. */
import type { PGlite } from "@electric-sql/pglite";

export type Row = Record<string, unknown>;
export type Db = { query(text: string, params?: unknown[]): Promise<Row[]> };

export const SCHEMA = [
  `create table if not exists players (
    id uuid primary key default gen_random_uuid(),
    name text not null,
    name_key text not null unique,
    created_at timestamptz not null default now()
  )`,
  `create table if not exists games (
    id uuid primary key default gen_random_uuid(),
    player_id uuid not null references players(id),
    seats smallint not null check (seats between 2 and 4),
    human smallint not null,
    bot text not null,
    status text not null check (status in ('playing', 'won', 'lost', 'drawn', 'left')),
    version int not null default 0,
    seed text not null,
    dice text not null,
    state jsonb not null,
    memory text not null,
    moves jsonb not null,
    log jsonb not null,
    started_at timestamptz not null default now(),
    updated_at timestamptz not null default now()
  )`,
  `create unique index if not exists one_open_game on games (player_id) where status = 'playing'`,
  `create index if not exists games_by_player on games (player_id, seats)`,
];

async function wrap(pg: PGlite): Promise<Db> {
  const db: Db = { query: async (text, params = []) => (await pg.query(text, params)).rows as Row[] };
  for (const s of SCHEMA) await db.query(s);
  return db;
}

export async function memoryDb(folder?: string): Promise<Db> {
  const { PGlite } = await import("@electric-sql/pglite");
  return wrap(new PGlite(folder));
}

async function connect(): Promise<Db> {
  const url = process.env.DATABASE_URL;
  if (url) {
    const { neon } = await import("@neondatabase/serverless");
    const sql = neon(url);
    return { query: async (text, params = []) => (await sql.query(text, params)) as Row[] };
  }
  if (process.env.VERCEL) throw new Error("DATABASE_URL is not set");
  return memoryDb(".data");
}

const shared = globalThis as unknown as { coupDb?: Promise<Db> };
export const getDb = () => (shared.coupDb ??= connect());
