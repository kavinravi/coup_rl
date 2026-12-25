"use client";
import { Component, type ReactNode } from "react";
import { rows, type Layout } from "@/lib/table";

const FACES = ["duke", "assassin", "captain", "ambassador", "contessa"];
type Props = { layout: Layout; seats: number; you: number; shown: { id: number; role: number } | null; picked: number[] };

/** The cards without the 3D table, for the moment before it has loaded and for browsers that can't draw it. */
export function Flat({ layout, seats, you, shown, picked }: Props) {
  const order = rows(layout, you);
  return (
    <div className="flat" aria-hidden>
      {Array.from({ length: seats }, (_, seat) => (
        <div key={seat} className={seat === you ? "hand" : "row"} style={seat === you ? undefined : { left: across(seat, you, seats) }}>
          {layout.cards.filter((c) => c.seat === seat && (seat !== you || c.at === "held")).sort((a, b) => order.get(a.id)!.place - order.get(b.id)!.place).map((c) => {
            const role = shown?.id === c.id ? shown.role : c.role;
            return <img key={c.id} src={`/cards/${role === null ? "back" : FACES[role]}.webp`} alt="" className={picked.includes(c.id) ? "picked" : ""} />;
          })}
        </div>
      ))}
    </div>
  );
}

/** Opponents sit side by side, starting on your left. */
export const across = (seat: number, you: number, seats: number) => `calc(var(--table) * ${((seat - you + seats) % seats) / seats})`;

/** If the 3D table fails, the game carries on without it. */
export class Safely extends Component<{ children: ReactNode; onFail: () => void }, { failed: boolean }> {
  state = { failed: false };
  static getDerivedStateFromError() { return { failed: true }; }
  componentDidCatch() { this.props.onFail(); }
  render() { return this.state.failed ? null : this.props.children; }
}
