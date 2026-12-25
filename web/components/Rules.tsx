"use client";
import { useEffect, useRef } from "react";
import * as E from "@/lib/engine";
import { ABILITIES } from "@/lib/words";

const CARDS = ["Duke", "Assassin", "Captain", "Ambassador", "Contessa"];

export function Rules({ open, onClose }: { open: boolean; onClose: () => void }) {
  const ref = useRef<HTMLDialogElement>(null);
  useEffect(() => { const d = ref.current!; if (open && !d.open) d.showModal(); if (!open && d.open) d.close(); }, [open]);
  return (
    <dialog ref={ref} className="rules" onClose={onClose} onClick={(e) => { if (e.target === ref.current) onClose(); }}>
      <div>
        <h2 tabIndex={-1}>Rules</h2>
        <p>Everyone has 2 cards. Lose both and you&rsquo;re out. The last player left wins.</p>
        <p>On your turn, use one card&rsquo;s ability or one of these:</p>
        <ul>{[E.K_INCOME, E.K_AID, E.K_COUP].map((k) => <li key={k}><b>{ABILITIES[k].name}:</b> {ABILITIES[k].does}</li>)}</ul>
        <div className="five">{CARDS.map((n) => <img key={n} src={`/cards/${n.toLowerCase()}.webp`} alt={n} width={630} height={880} />)}</div>
        <p>You can use any ability or block, even without the card. That&rsquo;s a bluff.</p>
        <p><b>Challenge</b> someone if you think they&rsquo;re bluffing. If they are, they lose a card. If they aren&rsquo;t, you do, and they swap the card they showed for a new one from the deck.</p>
        <p>With 10 coins or more, you must use Coup.</p>
        <button className="main" onClick={onClose}>Close</button>
      </div>
    </dialog>
  );
}
