/** Used by scripts/stats.ts only, never by app/. */
import type { Db } from "./db";

type SeatStats = { seats: number; games: number; wins: number };
type Score = { name: string; games: number; wins: number; seats: SeatStats[] };

export async function scores(db: Db): Promise<Score[]> {
  const rows = await db.query(
    `select p.name, g.seats, count(*)::int as games, (count(*) filter (where status = 'won'))::int as wins from games g join players p on p.id = g.player_id where status <> 'playing' group by p.id, p.name, g.seats order by g.seats`);
  const by = new Map<string, Score>();
  for (const r of rows as (SeatStats & { name: string })[]) {
    const s = by.get(r.name) ?? { name: r.name, games: 0, wins: 0, seats: [] };
    s.games += r.games; s.wins += r.wins;
    s.seats.push({ seats: r.seats, games: r.games, wins: r.wins });
    by.set(r.name, s);
  }
  return [...by.values()].sort((a, b) => b.wins - a.wins || a.games - b.games || a.name.localeCompare(b.name));
}
