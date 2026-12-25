import * as E from "./engine";
import type { View } from "./types";

/**
 * The blocks `seat` will be able to choose from if nobody stops the claim made against them. The rules ask about
 * challenging first and blocking second, but at the table it is one decision: challenge, block or allow.
 */
export function blocksAhead(v: View, seat: number): number[] {
  if (v.phase !== E.P_CHALLENGE || v.pending?.target !== seat) return [];
  return v.pending.kind === E.K_STEAL ? [E.BLOCK_CAPTAIN, E.BLOCK_AMBASSADOR] : v.pending.kind === E.K_ASSASSINATE ? [E.BLOCK_CONTESSA] : [];
}
