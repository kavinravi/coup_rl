import { answer, bodyOf, playerOf } from "@/lib/http";
import { newGame } from "@/lib/store";

export const POST = (r: Request) => answer(async (db) => {
  const b = await bodyOf(r);
  return newGame(db, playerOf(r), b.seats, b.leave);
});
