import { neon } from "@neondatabase/serverless";
import { scores } from "../lib/scores.ts";

const url = process.env.DATABASE_URL;
if (!url) throw new Error("Set DATABASE_URL first: vercel env pull .env.neon --environment production");
const sql = neon(url);
const rows = await scores({ query: async (text, params = []) => (await sql.query(text, params)) as Record<string, unknown>[] });
const rate = (s?: { games: number; wins: number }) => (s ? `${Math.round((100 * s.wins) / s.games)}% (${s.wins}/${s.games})` : "-");
if (!rows.length) console.log("No finished games yet");
else console.table(Object.fromEntries(rows.map((r) => [r.name, { all: rate(r), ...Object.fromEntries([2, 3, 4].map((n) => [`${n} players`, rate(r.seats.find((s) => s.seats === n))])) }])));
