import { answer, bodyOf, playerOf } from "@/lib/http";
import { profile, signIn } from "@/lib/store";

export const GET = (r: Request) => answer((db) => profile(db, playerOf(r)));
export const POST = (r: Request) => answer(async (db) => {
  const b = await bodyOf(r);
  return signIn(db, b.name, b.confirm === true);
});
