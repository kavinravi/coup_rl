"use client";
import { blocksAhead } from "@/lib/blocks";
import * as E from "@/lib/engine";
import type { Card } from "@/lib/table";
import type { View } from "@/lib/types";
import { ABILITIES } from "@/lib/words";
import { Crest } from "./Crest";

type Props = {
  v: View; names: string[]; aiming: number | null; setAiming: (a: number | null) => void; act: (moves: number[]) => void;
  cards: Card[]; picked: number[]; need: number; pick: (id: number) => void; confirm: () => void;
};

const ACTIONS = [
  { a: E.INCOME, kind: E.K_INCOME }, { a: E.FOREIGN_AID, kind: E.K_AID }, { a: E.COUP, kind: E.K_COUP },
  { a: E.TAX, kind: E.K_TAX }, { a: E.STEAL, kind: E.K_STEAL }, { a: E.ASSASSINATE, kind: E.K_ASSASSINATE }, { a: E.EXCHANGE, kind: E.K_EXCHANGE },
];

/** What you can do right now. A claim is marked as a bluff when you don't hold the card. */
export default function Choices({ v, names, aiming, setAiming, act, cards, picked, need, pick, confirm }: Props) {
  const has = (role: number) => v.hand.includes(role);
  const can = (a: number) => v.legal.includes(a);
  const seatOf = (move: number, first: number) => (v.you + move - first + 1) % v.seats;

  if (v.phase === E.P_ACTION && aiming !== null) {
    const { name } = ABILITIES[ACTIONS.find((x) => x.a === aiming)!.kind];
    return (
      <>
        <h2>{name} whom?</h2>
        <div className="stack">
          {v.legal.filter((a) => a >= aiming && a < aiming + 3).map((a) => {
            const p = v.players[seatOf(a, aiming)];
            return <button key={a} className="choice" onClick={() => act([a])}><b>{names[p.seat]}</b><span>{p.coins} {p.coins === 1 ? "coin" : "coins"}, {p.cards} {p.cards === 1 ? "card" : "cards"}</span></button>;
          })}
        </div>
        <button className="plain" onClick={() => setAiming(null)}>Choose something else</button>
      </>
    );
  }

  if (v.phase === E.P_ACTION) {
    const must = v.players[v.you].coins >= 10;
    return (
      <>
        <h2>Choose an action</h2>
        {must && <p>With 10 coins or more, you must use Coup.</p>}
        <div className="actions">
          {ACTIONS.map(({ a, kind }) => {
            const options = a >= E.STEAL ? v.legal.filter((x) => x >= a && x < a + 3) : can(a) ? [a] : [], role = E.claimedRole(kind), { name, does } = ABILITIES[kind];
            return (
              <button key={a} className="choice" disabled={!options.length} onClick={() => (options.length > 1 ? setAiming(a) : act(options))}>
                <Crest role={role < 0 ? null : role} /><span><b>{name}:</b> {does}</span>
                {role >= 0 && <em className={has(role) ? "true" : ""}>{has(role) ? E.ROLE_NAMES[role] : `Bluff ${E.ROLE_NAMES[role]}`}</em>}
              </button>
            );
          })}
        </div>
      </>
    );
  }

  if (v.phase === E.P_LOSE || v.phase === E.P_EXCHANGE) {
    const lose = v.phase === E.P_LOSE;
    return (
      <>
        <h2>{lose ? "Choose a card to lose" : `Return ${need} ${need === 1 ? "card" : "cards"}`}</h2>
        <div className="stack">
          {[...cards].sort((a, b) => a.slot - b.slot).map((c) => (
            <button key={c.id} className="choice" aria-pressed={picked.includes(c.id)} onClick={() => pick(c.id)}><Crest role={c.role} /><b>{E.ROLE_NAMES[c.role!]}</b></button>
          ))}
        </div>
        <button className="main" disabled={picked.length !== need} onClick={confirm}>{lose ? "Lose this card" : need === 1 ? "Return this card" : "Return these cards"}</button>
      </>
    );
  }

  const actor = names[v.current], kind = v.pending!.kind, { name } = ABILITIES[kind];
  const whom = v.pending!.target === null ? "" : v.pending!.target === v.you ? "you" : names[v.pending!.target];
  const move = `${actor} ${kind === E.K_AID ? "asks for" : "uses"} ${name}${whom && ` on ${whom}`}`;
  const effect = kind === E.K_AID ? "They take 2 coins." : kind === E.K_TAX ? "They take 3 coins." : kind === E.K_EXCHANGE ? "They draw 2 cards, then return 2."
    : kind === E.K_STEAL ? `They take 2 coins from ${whom}.` : whom === "you" ? "You lose a card." : `${whom} loses a card.`;

  const ahead = blocksAhead(v, v.you); // blocks you can already announce, while you could still challenge
  const blocks = ([[E.BLOCK_DUKE, E.DUKE], [E.BLOCK_CAPTAIN, E.CAPTAIN], [E.BLOCK_AMBASSADOR, E.AMBASSADOR], [E.BLOCK_CONTESSA, E.CONTESSA]] as const).filter(([a]) => ahead.includes(a) || can(a));
  if (blocks.length) return (
    <>
      <h2>{move}</h2>
      <p>{effect}{ahead.length > 0 && ` They say they have the ${E.ROLE_NAMES[E.claimedRole(kind)]}.`}</p>
      <div className="stack">
        {blocks.map(([a, role]) => (
          <button key={a} className="choice block" onClick={() => act(ahead.length ? [E.PASS, a] : [a])}>
            <Crest role={role} /><b>Block with {E.ROLE_NAMES[role]}</b>{!has(role) && <em>Bluff</em>}
          </button>
        ))}
      </div>
      <div className="pair">
        {ahead.length > 0 && <button className="plain" onClick={() => act([E.CHALLENGE])}>Challenge</button>}
        <button className="plain" onClick={() => act(ahead.length ? [E.PASS, E.PASS] : [E.PASS])}>Allow it</button>
      </div>
    </>
  );

  const blocked = v.phase === E.P_CHALLENGE_BLOCK, role = blocked ? v.block!.role : E.claimedRole(kind);
  return (
    <>
      <h2>{blocked ? `${names[v.block!.seat]} blocks ${v.current === v.you ? "your" : `${actor}’s`} ${name}` : move}</h2>
      <p>{!blocked && `${effect} `}They say they have the {E.ROLE_NAMES[role]}.</p>
      <div className="pair">
        <button className="plain" onClick={() => act([E.CHALLENGE])}>Challenge</button>
        <button className="plain" onClick={() => act([E.PASS])}>Allow it</button>
      </div>
    </>
  );
}
