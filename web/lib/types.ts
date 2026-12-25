/** What the browser is told. Nothing here may reveal a card the player could not see at a real table. */
export type Event = {
  seat: number;
  move: number; // see engine.ts; an exchange return is EV_RETURN, without the card
  target: number | null;
  role: number | null; // the role claimed, or the role that was challenged
  against: number | null; // whose claim was challenged
  result: 0 | 1 | 2; // 1: the challenged claim was true, 2: it was a bluff
  lost: { seat: number; role: number }[]; // cards turned face up by this move
};

export type View = {
  seats: number;
  you: number;
  phase: number;
  turn: number;
  current: number;
  toAct: number;
  pending: { kind: number; target: number | null } | null;
  block: { seat: number; role: number } | null;
  players: { seat: number; coins: number; cards: number; lost: number[] }[];
  hand: number[];
  legal: number[]; // your moves, empty when it is not up to you
  over: boolean;
  winner: number | null;
  revealed: { seat: number; cards: number[] }[] | null; // once the game is over
};

export type Frame = { event: Event | null; view: View };
export type Status = "playing" | "won" | "lost" | "drawn" | "left";
export type Player = { id: string; name: string };
export type Profile = { player: Player; active: string | null };
export type SignIn =
  | { status: "ok"; player: Player }
  | { status: "taken"; name: string; suggestion: string };
export type GameReply = { id: string; version: number; status: Status; view: View; frames: Frame[]; log: Event[] };
