import type { GameReply, Player, Profile, SignIn } from "./types";

const KEY = "coup.player";
/** Who this page is playing as. Storage only carries it to the next visit: another tab may sign in as somebody else, and some browsers block it. */
let me: Player | null | undefined;
export const remembered = (): Player | null => {
  if (me === undefined) {
    me = null;
    try { const p = JSON.parse(localStorage.getItem(KEY) ?? "null"); if (/^[\w-]+$/.test(typeof p?.id === "string" ? p.id : "")) me = p; } catch { /* nothing usable */ }
  }
  return me!;
};
export const remember = (p: Player | null) => {
  me = p;
  try { if (p) localStorage.setItem(KEY, JSON.stringify(p)); else localStorage.removeItem(KEY); } catch { /* private window */ }
};

export class Refused extends Error { constructor(m: string, readonly status: number) { super(m); } }

async function call<T>(path: string, body?: unknown): Promise<T> {
  let r: Response;
  try {
    r = await fetch(path, {
      method: body === undefined ? "GET" : "POST",
      headers: { "content-type": "application/json", "x-player": remembered()?.id ?? "" },
      body: body === undefined ? undefined : JSON.stringify(body),
    });
  } catch { throw new Refused("Can't reach the server. Check your connection and try again.", 0); }
  const data = await r.json().catch(() => ({}));
  if (!r.ok) throw new Refused(data.error ?? "Something went wrong. Try again.", r.status);
  return data as T;
}

export const api = {
  signIn: (name: string, confirm = false) => call<SignIn>("/api/players", { name, confirm }),
  profile: () => call<Profile>("/api/players"),
  newGame: (seats: number, leave: string | null) => call<GameReply>("/api/games", { seats, leave }),
  game: (id: string) => call<GameReply>(`/api/games/${id}`),
  move: (id: string, version: number, moves: number[]) => call<GameReply>(`/api/games/${id}`, { version, moves }),
};
