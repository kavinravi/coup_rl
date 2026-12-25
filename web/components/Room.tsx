"use client";
import dynamic from "next/dynamic";
import { useCallback, useEffect, useLayoutEffect, useMemo, useRef, useState } from "react";
import { api, Refused, remember, remembered } from "@/lib/api";
import { blocksAhead } from "@/lib/blocks";
import * as E from "@/lib/engine";
import { advance, empty, lay, provenCard, type Layout } from "@/lib/table";
import type { Event, Frame, GameReply, Profile, View } from "@/lib/types";
import { line, opening, reply as answer, say, verdict } from "@/lib/words";
import Choices from "./Choices";
import { across, Flat, Safely } from "./Flat";
import { Lobby } from "./Lobby";
import { Rules } from "./Rules";

const Scene = dynamic(() => import("./Scene"), { ssr: false });

type Table = { id: string; version: number; view: View; layout: Layout };

/** How long a move stays on the table before the next one, in milliseconds. */
function pause(f: Frame): number {
  const e = f.event;
  if (!e) return 2200;
  if (e.seat === f.view.you) return e.move === E.CHALLENGE ? 1500 : e.lost.length ? 1300 : 350;
  if (e.move === E.PASS) return e.lost.length ? 1500 : 650;
  if (e.move === E.CHALLENGE) return 1900;
  if (e.move === E.EV_RETURN) return 550;
  if (e.move >= E.CARD) return 1300;
  return 1650;
}

export default function Room() {
  const [me, setMe] = useState<Profile | null>(null);
  const [ready, setReady] = useState(false);
  const [table, setTable] = useState<Table | null>(null);
  const [log, setLog] = useState<{ key: number; text: string }[]>([]);
  const [speech, setSpeech] = useState<{ seat: number; text: string } | null>(null);
  const [shown, setShown] = useState<{ id: number; role: number } | null>(null);
  const [note, setNote] = useState(""); // what just happened, under whose turn it is
  const [turn, setTurn] = useState<number | null>(null); // whose turn is being shown; nobody's while the cards are dealt
  const [busy, setBusy] = useState(false);
  const [error, setError] = useState<string | null>(null);
  const [picked, setPicked] = useState<number[]>([]);
  const [aiming, setAiming] = useState<number | null>(null); // the targeted move waiting for a name
  const [rules, setRules] = useState(false);
  const [drawn, setDrawn] = useState(false); // the 3D table is up
  const [fast, setFast] = useState(false);
  const [covered, setCovered] = useState(0); // how much of the screen the panel takes up at the bottom
  const hurry = useRef(false), run = useRef(0), lines = useRef(0), visit = useRef(0), since = useRef(0);
  const panel = useRef<HTMLElement>(null), end = useRef<HTMLElement>(null);

  const refresh = useCallback(async () => {
    try { setMe(remembered() ? await api.profile() : null); setReady(true); } catch (e) {
      if ((e as Refused).status === 401) { remember(null); setMe(null); setReady(true); } else setError((e as Error).message);
    }
  }, []);
  useEffect(() => { void refresh(); }, [refresh]);

  const [chosen, setChosen] = useState(3); // players for the next game
  const seats = table?.view.seats ?? chosen, you = table?.view.you ?? 0;
  const namesFor = useCallback((v: View) => Array.from({ length: v.seats }, (_, s) => (s === v.you ? "You" : `Bot ${(s - v.you + v.seats) % v.seats}`)), []);
  const names = useMemo(() => (table ? namesFor(table.view) : ["You"]), [table, namesFor]);

  const wait = useCallback(async (ms: number) => {
    const until = performance.now() + ms; // by the clock: browsers slow timers down in a tab you're not looking at
    while (performance.now() < until && !hurry.current) await new Promise((r) => setTimeout(r, 50));
    if (hurry.current) await new Promise((r) => setTimeout(r, 60));
  }, []);

  const write = useCallback((e: Event, v: View) => {
    if (e.move === E.PASS && !e.lost.length) return; // silence isn't news
    const text = line(e, namesFor(v), v.you, v.over);
    setLog((l) => [...l, { key: lines.current++, text }].slice(-80));
  }, [namesFor]);

  /** Show what happened one move at a time, the way it would unfold at a table. */
  const unfold = useCallback(async (reply: GameReply, from: Table | null) => {
    const mine = ++run.current;
    setBusy(true); setPicked([]); setAiming(null); setFast(false); hurry.current = false;
    let now = from?.layout ?? null, before = from?.view ?? reply.frames[0].view;
    for (const f of reply.frames) {
      const e = f.event, who = namesFor(f.view);
      if (e?.move === E.PASS && now && blocksAhead(before, e.seat).length) { // not challenging, but they may still block: nothing to announce yet
        now = advance(now, f); before = f.view;
        setTable({ id: reply.id, version: reply.version, view: f.view, layout: now });
        continue;
      }
      setTurn(before.current); // a finished move stays on show before the turn passes on
      if (!e) setNote(f.view.turn > 1 || f.view.over ? "" : `${f.view.current === f.view.you ? "You go" : `${who[f.view.current]} goes`} first`);
      if (e && now) {
        const mineToSay = e.seat === f.view.you;
        setSpeech(mineToSay ? null : { seat: e.seat, text: say(e, who, f.view.you) });
        setNote(opening(e, who, f.view.you));
        const settle = () => {
          setNote(verdict(e, who, f.view.you, f.view.over));
          setSpeech(e.against === f.view.you ? null : { seat: e.against!, text: answer(e, f.view.you) });
        };
        if (e.result === 1 && e.against !== null) { // the claim was true: the card is held up, then swapped
          await wait(750);
          if (run.current !== mine) return;
          settle();
          setShown({ id: provenCard(now, e.against, e.role!, f.view.you), role: e.role! });
          await wait(1700);
          if (run.current !== mine) return;
          setShown(null);
        } else if (e.result === 2) {
          await wait(800);
          if (run.current !== mine) return;
          settle();
        }
        write(e, f.view);
      }
      now = now ? advance(now, f) : lay(f.view);
      before = f.view;
      setTable({ id: reply.id, version: reply.version, view: f.view, layout: now });
      await wait(pause(f));
      if (run.current !== mine) return;
      if (!f.view.players[f.view.you].cards) break; // you're out, so the game is over for you
    }
    setSpeech(null); setBusy(false); setTurn(reply.view.current);
    if (reply.view.over) void refresh();
  }, [namesFor, refresh, wait, write]);

  /** Talk to the server, unless the player has walked away from the table by the time it answers. */
  const attempt = async (work: (gone: () => boolean) => Promise<void>) => {
    const mine = visit.current, gone = () => visit.current !== mine;
    setError(null); setBusy(true);
    try { await work(gone); } catch (e) { if (!gone()) { setBusy(false); setError((e as Error).message); } }
  };

  const leave = (why: string | null = null) => {
    if (table) setMe((m) => m && { ...m, active: table.view.over ? null : table.id });
    visit.current++; run.current++;
    setTable(null); setSpeech(null); setShown(null); setBusy(false); setError(why); setLog([]);
    void refresh();
  };

  const deal = (n: number) => attempt(async (gone) => {
    setTurn(null); setNote("");
    let reply: GameReply;
    try { reply = await api.newGame(n, me?.active ?? null); } catch (e) {
      if (e instanceof Refused && e.status === 409 && !gone()) return leave(e.message); // the menu offers to resume it
      throw e;
    }
    if (gone()) return;
    setLog([]);
    await unfold(reply, null);
  });

  const show = async (reply: GameReply) => {
    if (reply.status === "left") return leave(REPLACED);
    setLog(reply.log.filter((e) => e.move !== E.PASS || e.lost.length).slice(-80).map((e) => ({ key: lines.current++, text: line(e, namesFor(reply.view), reply.view.you) })));
    await unfold(reply, null);
  };

  const resume = (id: string) => attempt(async (gone) => {
    const reply = await api.game(id);
    if (!gone()) await show(reply);
  });

  const act = (moves: number[]) => {
    if (!table || busy) return;
    void attempt(async (gone) => {
      setAiming(null); setNote("");
      let reply: GameReply, current = true;
      try { reply = await api.move(table.id, table.version, moves); } catch (e) {
        if (gone() || !(e instanceof Refused)) throw e;
        if (e.status === 404) return leave(REPLACED);
        if (e.status !== 409) throw e;
        reply = await api.game(table.id); current = false; // another tab, or a click that did get through
      }
      if (!gone()) await (current ? unfold(reply, table) : show(reply));
    });
  };

  const v = table?.view, yourMove = !!v && !busy && !v.over && v.toAct === v.you;
  const choosing = yourMove && (v.phase === E.P_LOSE || v.phase === E.P_EXCHANGE);
  const need = !v || !choosing ? 0 : v.phase === E.P_LOSE ? 1 : v.hand.length - (2 - v.players[v.you].lost.length);
  const pick = (id: number) => setPicked((p) => (p.includes(id) ? p.filter((x) => x !== id) : [...p, id].slice(-need)));
  const confirm = () => {
    const roles = picked.map((id) => table!.layout.cards.find((c) => c.id === id)!.role!).sort((a, b) => a - b);
    void act(roles.map((r) => E.CARD + r));
  };
  const targets = yourMove && aiming !== null ? v.legal.filter((a) => a >= aiming && a < aiming + 3).map((a) => (v.you + a - aiming + 1) % v.seats) : [];
  const over = !!v && !busy && (v.over || v.players[v.you].cards === 0);

  const hasPanel = !!table && (yourMove || (!!error && !over));
  useLayoutEffect(() => {
    if (!hasPanel) return setCovered(0);
    const watch = new ResizeObserver(() => setCovered(panel.current?.offsetHeight ?? 0));
    watch.observe(panel.current!);
    return () => watch.disconnect();
  }, [hasPanel]);

  // A tap meant for whatever was there before must not answer the question that just appeared.
  useLayoutEffect(() => { since.current = performance.now(); }, [busy, aiming]);
  const settled = (e: React.MouseEvent) => { if (performance.now() - since.current < 350) { e.stopPropagation(); e.preventDefault(); } };
  useEffect(() => { if (over) end.current?.focus(); }, [over]);

  const speedUp = () => { hurry.current = true; setFast(true); };
  useEffect(() => {
    const key = (e: KeyboardEvent) => { if (e.key === " " && busy && !(e.target as HTMLElement).closest("button, input, select, dialog")) { e.preventDefault(); speedUp(); } };
    window.addEventListener("keydown", key);
    return () => window.removeEventListener("keydown", key);
  }, [busy]);

  return (
    <main className={`room ${table ? "playing" : "waiting"} ${drawn ? "" : "undrawn"}`} style={{ "--covered": `${covered}px` } as React.CSSProperties} data-table>
      <div className="scene">
        <Safely onFail={() => setDrawn(false)}>
          <Scene lobby={!table} layout={table?.layout ?? IDLE} seats={seats} you={you} shown={shown} picked={picked} covered={covered} onReady={setDrawn} onCard={choosing ? pick : undefined} />
        </Safely>
      </div>
      {table && !drawn && <Flat layout={table.layout} seats={seats} you={you} shown={shown} picked={picked} />}

      {!table && <Lobby seats={chosen} setSeats={setChosen} me={me} ready={ready} busy={busy} error={error} onSignedIn={(p) => { remember(p); void refresh(); }} onSignOut={() => { remember(null); setMe(null); }} onDeal={deal} onResume={resume} onRetry={() => { setError(null); void refresh(); }} onRules={() => setRules(true)} />}

      {table && v && (
        <>
          <header className="bar">
            <button className="quiet" onClick={() => leave()}>Leave</button>
            <button className="quiet" onClick={() => setRules(true)}>Rules</button>
          </header>
          {!over && turn !== null && (
            <div className={`turn ${turn === v.you ? "mine" : ""}`} role="status">
              <strong>{turn === v.you ? "Your turn" : `${names[turn]}’s turn`}</strong>
              <span>{busy ? note : turn !== v.you ? "Waiting for you" : v.phase === E.P_ACTION ? "Choose an action" : "Make your choice"}</span>
            </div>
          )}

          {v.players.filter((p) => p.seat !== v.you).map((p) => (
            <button key={p.seat} disabled={!targets.includes(p.seat)} onClick={() => act([aiming! + ((p.seat - v.you + v.seats) % v.seats) - 1])}
              className={`plate ${p.cards ? "" : "gone"} ${!v.over && (turn === p.seat || targets.includes(p.seat)) ? "lit" : ""}`} style={drawn ? { left: `var(--plate-${p.seat}-x)`, top: `var(--plate-${p.seat}-y)` } : { left: across(p.seat, you, seats) }}>
              <strong>{names[p.seat]}</strong>
              <span>{p.cards ? `${p.coins} ${p.coins === 1 ? "coin" : "coins"}` : "out"}</span>
            </button>
          ))}

          {speech?.text && (
            <p className={`speech ${speech.text.length < 12 ? "short" : ""}`} key={speech.seat + speech.text} style={{ "--x": drawn ? `var(--speech-${speech.seat}-x)` : across(speech.seat, you, seats), "--y": drawn ? `var(--speech-${speech.seat}-y)` : "36%" } as React.CSSProperties}>{speech.text}</p>
          )}

          <ol className="log" aria-live="polite" aria-label="What has happened">{log.slice(-4).map((l) => <li key={l.key}>{l.text}</li>)}</ol>

          <div className={`plate own ${!v.over && turn === v.you ? "lit" : ""}`}><strong>You</strong><span>{v.players[v.you].coins} {v.players[v.you].coins === 1 ? "coin" : "coins"}</span></div>

          {busy && !fast && <button className="quiet speed" onClick={speedUp}>Speed up</button>}
          {hasPanel && <section className="panel" ref={panel} onClickCapture={settled} aria-label="Your choices">
            {error && <p className="error" role="alert">{error}</p>}
            {yourMove && <Choices v={v} names={names} aiming={aiming} setAiming={setAiming} act={act} picked={picked} need={need} confirm={confirm} cards={table.layout.cards.filter((c) => c.at === "held" && c.seat === v.you)} pick={pick} />}
          </section>}
          {over && (
            <div className="end" onClickCapture={settled}>
              <section className="sheet" ref={end} tabIndex={-1} role="dialog" aria-label="Game over">
                <h2>Game over</h2>
                <p>{v.winner === v.you ? "You win!" : v.over && v.winner === null ? "It’s a draw" : "You lose"}</p>
                {error && <p className="error" role="alert">{error}</p>}
                <button className="main" onClick={() => deal(v.seats)}>Play again</button>
                <button className="plain" onClick={() => leave()}>Main menu</button>
              </section>
            </div>
          )}
        </>
      )}
      <Rules open={rules} onClose={() => setRules(false)} />
    </main>
  );
}

const IDLE = empty(), REPLACED = "You started a newer game in another tab.";
