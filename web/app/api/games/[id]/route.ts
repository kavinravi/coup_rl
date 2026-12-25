import { answer, bodyOf, playerOf } from "@/lib/http";
import { game, move } from "@/lib/store";

type Ctx = { params: Promise<{ id: string }> };
export const GET = (r: Request, c: Ctx) => answer(async (db) => game(db, playerOf(r), (await c.params).id));
export const POST = (r: Request, c: Ctx) => answer(async (db) => {
  const b = await bodyOf(r);
  return move(db, playerOf(r), (await c.params).id, b.version, b.moves);
});
