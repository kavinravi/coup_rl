import { getDb, type Db } from "./db";
import { Problem } from "./store";

/** Run a request against the database and turn a Problem into a message the page can show. */
export async function answer(work: (db: Db) => Promise<unknown>): Promise<Response> {
  try {
    return Response.json(await work(await getDb()), { headers: { "cache-control": "no-store" } });
  } catch (e) {
    if (e instanceof Problem) return Response.json({ error: e.message }, { status: e.code });
    console.error(e);
    return Response.json({ error: "The server had a problem. Try again in a moment." }, { status: 500 });
  }
}

export const playerOf = (r: Request) => r.headers.get("x-player") ?? "";
export const bodyOf = async (r: Request): Promise<Record<string, unknown>> => {
  const b = await r.json().catch(() => null);
  return b && typeof b === "object" ? b : {};
};
