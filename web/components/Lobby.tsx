"use client";
import { useState } from "react";
import { api } from "@/lib/api";
import type { Player, Profile, SignIn } from "@/lib/types";

type Props = {
  me: Profile | null; ready: boolean; busy: boolean; error: string | null;
  seats: number; setSeats: (n: number) => void; onSignedIn: (p: Player) => void; onSignOut: () => void; onDeal: (seats: number) => void; onResume: (id: string) => void; onRetry: () => void; onRules: () => void;
};
const TAKEN = (r: SignIn): r is Extract<SignIn, { status: "taken" }> => r.status === "taken";

export function Lobby({ me, ready, busy, error, seats, setSeats, onSignedIn, onSignOut, onDeal, onResume, onRetry, onRules }: Props) {
  return (
    <div className="lobby">
      <div className="spread" aria-hidden>{["contessa", "captain", "duke", "assassin", "ambassador"].map((c) => <img key={c} src={`/cards/${c}.webp`} alt="" />)}</div>
      <section className="sheet">
        <h1>Coup</h1>
        {!ready ? (error ? <button className="main" onClick={onRetry}>Try again</button> : <p className="muted">Loading</p>) : !me ? <SignInForm onSignedIn={onSignedIn} /> : (
          <>
            <p className="who">Playing as <strong>{me.player.name}</strong> <button className="link" onClick={onSignOut}>Not you?</button></p>
            {me.active && (
              <div className="open">
                <button className="main" disabled={busy} onClick={() => onResume(me.active!)}>Resume game</button>
              </div>
            )}
            <form onSubmit={(e) => { e.preventDefault(); onDeal(seats); }}>
              <label htmlFor="seats">Players</label>
              <select id="seats" value={seats} onChange={(e) => setSeats(Number(e.target.value))}>
                <option value={2}>2: you and 1 bot</option>
                <option value={3}>3: you and 2 bots</option>
                <option value={4}>4: you and 3 bots</option>
              </select>
              <button className={me.active ? "plain" : "main"} disabled={busy}>{me.active ? "New game" : "Play"}</button>
            </form>
          </>
        )}
        {error && <p className="error" role="alert">{error}</p>}
        <button className="link" onClick={onRules}>Rules</button>
      </section>
    </div>
  );
}

/** Zach and zach are the same person until someone says otherwise, so a known name asks before joining it. */
function SignInForm({ onSignedIn }: { onSignedIn: (p: Player) => void }) {
  const [name, setName] = useState(""), [error, setError] = useState<string | null>(null), [busy, setBusy] = useState(false);
  const [taken, setTaken] = useState<Extract<SignIn, { status: "taken" }> | null>(null), [other, setOther] = useState(false);

  const go = async (as: string, confirm = false) => {
    setBusy(true); setError(null);
    try {
      const r = await api.signIn(as, confirm);
      if (TAKEN(r)) { setTaken(r); setOther(false); } else onSignedIn(r.player);
    } catch (e) { setError((e as Error).message); }
    setBusy(false);
  };

  if (taken && !other) return (
    <div className="taken">
      <p><strong>{taken.name}</strong> already plays here. Is that you?</p>
      <button className="main" disabled={busy} onClick={() => go(taken.name, true)}>Yes, that&rsquo;s me</button>
      <button className="plain" disabled={busy} onClick={() => { setOther(true); setName(taken.suggestion); }}>No, I&rsquo;m someone else</button>
      {error && <p className="error" role="alert">{error}</p>}
    </div>
  );
  return (
    <form onSubmit={(e) => { e.preventDefault(); void go(name); }}>
      <label htmlFor="name">{other ? "Pick a name that sets you apart" : "Your name"}</label>
      <input id="name" value={name} onChange={(e) => setName(e.target.value)} maxLength={24} autoComplete="nickname" autoCapitalize="words" autoFocus={other} required />
      <button className="main" disabled={busy || !name.trim()}>Continue</button>
      {error && <p className="error" role="alert">{error}</p>}
    </form>
  );
}
