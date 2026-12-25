/**
 * Coup rules for 2-4 players: a line-for-line port of coup/engine.py, which has the tests and RULES.md.
 * tests/parity.test.ts replays games recorded from the Python version and compares every position.
 */
export const DUKE = 0, ASSASSIN = 1, CAPTAIN = 2, AMBASSADOR = 3, CONTESSA = 4;
export const ROLE_NAMES = ["Duke", "Assassin", "Captain", "Ambassador", "Contessa"] as const;

// Moves. Targets are relative: STEAL + k targets the (k+1)-th seat after the actor.
export const INCOME = 0, FOREIGN_AID = 1, TAX = 2, EXCHANGE = 3, STEAL = 4, ASSASSINATE = 7, COUP = 10;
export const PASS = 13, CHALLENGE = 14;
export const BLOCK_DUKE = 15, BLOCK_CAPTAIN = 16, BLOCK_AMBASSADOR = 17, BLOCK_CONTESSA = 18;
export const CARD = 19, N_ACTIONS = 24, EV_RETURN = 24;

export const K_INCOME = 0, K_AID = 1, K_TAX = 2, K_EXCHANGE = 3, K_STEAL = 4, K_ASSASSINATE = 5, K_COUP = 6;
export const P_ACTION = 0, P_CHALLENGE = 1, P_BLOCK = 2, P_CHALLENGE_BLOCK = 3, P_LOSE = 4, P_EXCHANGE = 5, P_OVER = 6;

const THEN_END_TURN = 0, THEN_BLOCK_STEP = 1, THEN_RESOLVE = 2, THEN_WAIT = 3;
const MAX_TURNS = 200;

export const N = 0, PHASE = 1, CUR = 2, TO_ACT = 3, ACT = 4, TARGET = 5, BLOCKER = 6, BLOCK_ROLE = 7;
export const AFTER = 8, RETURNS = 9, FIRST_RETURN = 10, TURN = 11, WINNER = 12;
export const EV_ACTOR = 13, EV_ACTION = 14, EV_RESULT = 15, EV_ROLE = 16;
export const COINS = 17, HAND = 21, LOST = 41, DECK = 61, CLAIMS = 66, STATE_SIZE = 86;
export const CLAIM_NONE = 0, CLAIM_TRUE = 1, CLAIM_FALSE = 2;

export type State = Int16Array;
/** The deck's dice: a splitmix64 stream. */
export type Rng = { x: bigint };

const M64 = (1n << 64n) - 1n;

export function randBelow(rng: Rng, n: number): number {
  rng.x = (rng.x + 0x9e3779b97f4a7c15n) & M64;
  let z = rng.x;
  z = ((z ^ (z >> 30n)) * 0xbf58476d1ce4e5b9n) & M64;
  z = ((z ^ (z >> 27n)) * 0x94d049bb133111ebn) & M64;
  z ^= z >> 31n;
  return Number((z >> 33n) % BigInt(n));
}

function draw(st: State, rng: Rng, p: number) {
  let left = 0;
  for (let r = 0; r < 5; r++) left += st[DECK + r];
  let k = randBelow(rng, left);
  for (let r = 0; r < 5; r++) {
    k -= st[DECK + r];
    if (k < 0) {
      st[DECK + r]--;
      st[HAND + 5 * p + r]++;
      return;
    }
  }
}

export function influence(st: State, p: number): number {
  let c = 0;
  for (let r = 0; r < 5; r++) c += st[HAND + 5 * p + r];
  return c;
}

export function reset(rng: Rng, n: number): State {
  const st = new Int16Array(STATE_SIZE);
  st[N] = n;
  st[ACT] = st[TARGET] = st[BLOCKER] = st[BLOCK_ROLE] = -1;
  st[WINNER] = st[EV_ACTOR] = st[EV_ACTION] = st[EV_ROLE] = -1;
  for (let r = 0; r < 5; r++) st[DECK + r] = 3;
  for (let p = 0; p < n; p++) {
    st[COINS + p] = 2;
    draw(st, rng, p);
    draw(st, rng, p);
  }
  st[CUR] = st[TO_ACT] = randBelow(rng, n);
  if (n === 2) st[COINS + st[CUR]] = 1;
  return st;
}

function nextAlive(st: State, p: number): number {
  for (let k = 1; k <= st[N]; k++) {
    const q = (p + k) % st[N];
    if (influence(st, q) > 0) return q;
  }
  return p;
}

/** Next living seat after `after`, or -1 once we are back at the claimant. */
function nextResponder(st: State, claimant: number, after: number): number {
  for (let q = (after + 1) % st[N]; q !== claimant; q = (q + 1) % st[N]) if (influence(st, q) > 0) return q;
  return -1;
}

function endTurn(st: State) {
  st[ACT] = st[TARGET] = st[BLOCKER] = st[BLOCK_ROLE] = -1;
  st[TURN]++;
  if (st[TURN] >= MAX_TURNS) {
    st[PHASE] = P_OVER;
    return;
  }
  st[CUR] = st[TO_ACT] = nextAlive(st, st[CUR]);
  st[PHASE] = P_ACTION;
}

function lose(st: State, p: number, role: number): number {
  st[HAND + 5 * p + role]--;
  st[LOST + 5 * p + role]++;
  if (influence(st, p) === 0) {
    st[COINS + p] = 0;
    let alive = 0, last = -1;
    for (let q = 0; q < st[N]; q++) if (influence(st, q) > 0) { alive++; last = q; }
    if (alive === 1) {
      st[PHASE] = P_OVER;
      st[WINNER] = last;
      return THEN_WAIT;
    }
  }
  return st[AFTER];
}

/** With two cards the player is always asked which, even for a pair: skipping would reveal the pair. */
function startLoss(st: State, p: number, after: number): number {
  st[AFTER] = after;
  if (influence(st, p) === 1) {
    for (let r = 0; r < 5; r++) if (st[HAND + 5 * p + r] > 0) return lose(st, p, r);
  }
  st[PHASE] = P_LOSE;
  st[TO_ACT] = p;
  return THEN_WAIT;
}

function blockStep(st: State): number {
  const p = st[CUR], k = st[ACT], t = st[TARGET];
  if (k === K_AID) {
    st[PHASE] = P_BLOCK;
    st[TO_ACT] = nextResponder(st, p, p);
  } else if (k === K_STEAL || k === K_ASSASSINATE) {
    if (influence(st, t) === 0) return THEN_END_TURN;
    st[PHASE] = P_BLOCK;
    st[TO_ACT] = t;
  } else return THEN_RESOLVE;
  return THEN_WAIT;
}

function resolve(st: State, rng: Rng): number {
  const p = st[CUR], k = st[ACT], t = st[TARGET];
  if (t >= 0 && influence(st, t) === 0) return THEN_END_TURN; // the target died bluffing a block
  if (k === K_AID) st[COINS + p] += 2;
  else if (k === K_TAX) st[COINS + p] += 3;
  else if (k === K_STEAL) {
    const got = Math.min(2, st[COINS + t]);
    st[COINS + t] -= got;
    st[COINS + p] += got;
  } else if (k === K_ASSASSINATE) return startLoss(st, t, THEN_END_TURN);
  else if (k === K_EXCHANGE) {
    draw(st, rng, p);
    draw(st, rng, p);
    st[PHASE] = P_EXCHANGE;
    st[TO_ACT] = p;
    st[RETURNS] = 2;
    st[FIRST_RETURN] = 0;
    return THEN_WAIT;
  }
  return THEN_END_TURN;
}

function challenge(st: State, rng: Rng, challenger: number, claimant: number, role: number, ifTrue: number, ifFalse: number): number {
  st[EV_ROLE] = role;
  if (st[HAND + 5 * claimant + role] > 0) {
    st[EV_RESULT] = CLAIM_TRUE;
    st[HAND + 5 * claimant + role]--;
    st[DECK + role]++;
    draw(st, rng, claimant);
    return startLoss(st, challenger, ifTrue);
  }
  st[EV_RESULT] = CLAIM_FALSE;
  return startLoss(st, claimant, ifFalse);
}

export function claimedRole(kind: number): number {
  return kind === K_TAX ? DUKE : kind === K_ASSASSINATE ? ASSASSIN : kind === K_STEAL ? CAPTAIN : kind === K_EXCHANGE ? AMBASSADOR : -1;
}

function nextOr(st: State, claimant: number, p: number, then: number): number {
  const q = nextResponder(st, claimant, p);
  if (q < 0) return then;
  st[TO_ACT] = q;
  return THEN_WAIT;
}

function declare(st: State, p: number, a: number): number {
  const kind = a < STEAL ? a : K_STEAL + Math.floor((a - STEAL) / 3);
  const target = a < STEAL ? -1 : (p + ((a - STEAL) % 3) + 1) % st[N];
  st[ACT] = kind;
  st[TARGET] = target;
  const role = claimedRole(kind);
  if (role >= 0) {
    st[CLAIMS + 5 * p + role]++;
    if (kind === K_ASSASSINATE) st[COINS + p] -= 3;
    st[PHASE] = P_CHALLENGE;
    st[TO_ACT] = nextResponder(st, p, p);
    return THEN_WAIT;
  }
  if (kind === K_INCOME) {
    st[COINS + p]++;
    return THEN_END_TURN;
  }
  if (kind === K_AID) return THEN_BLOCK_STEP;
  st[COINS + p] -= 7;
  return startLoss(st, target, THEN_END_TURN);
}

/** Apply move `a` for the player in TO_ACT. The move must be legal. */
export function step(st: State, rng: Rng, a: number) {
  const p = st[TO_ACT], ph = st[PHASE], cur = st[CUR];
  st[EV_ACTOR] = p;
  st[EV_ACTION] = a;
  st[EV_RESULT] = CLAIM_NONE;
  st[EV_ROLE] = -1;
  let then = THEN_WAIT;

  if (ph === P_ACTION) then = declare(st, p, a);
  else if (ph === P_CHALLENGE) {
    if (a === PASS) then = nextOr(st, cur, p, THEN_BLOCK_STEP);
    else {
      const role = claimedRole(st[ACT]);
      if (st[ACT] === K_ASSASSINATE && st[HAND + 5 * cur + role] === 0) st[COINS + cur] += 3;
      then = challenge(st, rng, p, cur, role, THEN_BLOCK_STEP, THEN_END_TURN);
    }
  } else if (ph === P_BLOCK) {
    if (a !== PASS) {
      const role = [DUKE, CAPTAIN, AMBASSADOR, CONTESSA][a - BLOCK_DUKE];
      st[BLOCKER] = p;
      st[BLOCK_ROLE] = role;
      st[CLAIMS + 5 * p + role]++;
      st[PHASE] = P_CHALLENGE_BLOCK;
      st[TO_ACT] = nextResponder(st, p, p);
    } else then = st[ACT] === K_AID ? nextOr(st, cur, p, THEN_RESOLVE) : THEN_RESOLVE;
  } else if (ph === P_CHALLENGE_BLOCK) {
    then = a === PASS
      ? nextOr(st, st[BLOCKER], p, THEN_END_TURN)
      : challenge(st, rng, p, st[BLOCKER], st[BLOCK_ROLE], THEN_END_TURN, THEN_RESOLVE);
  } else if (ph === P_LOSE) then = lose(st, p, a - CARD);
  else if (ph === P_EXCHANGE) {
    const r = a - CARD;
    st[HAND + 5 * p + r]--;
    st[DECK + r]++;
    st[RETURNS]--;
    st[FIRST_RETURN] = r;
    st[EV_ACTION] = EV_RETURN; // which card it was is private
    if (st[RETURNS] === 0) then = THEN_END_TURN;
  }

  while (then !== THEN_WAIT) {
    if (then === THEN_BLOCK_STEP) then = blockStep(st);
    else if (then === THEN_RESOLVE) then = resolve(st, rng);
    else {
      endTurn(st);
      then = THEN_WAIT;
    }
  }
}

/** 1 for each legal move of the player in TO_ACT. */
export function legalMask(st: State): Uint8Array {
  const out = new Uint8Array(N_ACTIONS);
  const p = st[TO_ACT], ph = st[PHASE];
  if (ph === P_ACTION) {
    const n = st[N], coins = st[COINS + p];
    for (let k = 0; k < n - 1; k++) {
      if (influence(st, (p + k + 1) % n) > 0) {
        out[COUP + k] = +(coins >= 7);
        out[STEAL + k] = +(coins < 10);
        out[ASSASSINATE + k] = +(coins >= 3 && coins < 10);
      }
    }
    if (coins < 10) out.fill(1, 0, STEAL);
  } else if (ph === P_CHALLENGE || ph === P_CHALLENGE_BLOCK) out[PASS] = out[CHALLENGE] = 1;
  else if (ph === P_BLOCK) {
    out[PASS] = 1;
    if (st[ACT] === K_AID) out[BLOCK_DUKE] = 1;
    else if (st[ACT] === K_STEAL) out[BLOCK_CAPTAIN] = out[BLOCK_AMBASSADOR] = 1;
    else out[BLOCK_CONTESSA] = 1;
  } else if (ph === P_LOSE) {
    for (let r = 0; r < 5; r++) out[CARD + r] = +(st[HAND + 5 * p + r] > 0);
  } else if (ph === P_EXCHANGE) {
    // Returning X then Y equals Y then X, so offer cards in role order only.
    if (st[RETURNS] === 1) for (let r = st[FIRST_RETURN]; r < 5; r++) out[CARD + r] = +(st[HAND + 5 * p + r] > 0);
    else {
      let above = 0;
      for (let r = 4; r >= 0; r--) {
        const have = st[HAND + 5 * p + r];
        out[CARD + r] = +(have > 1 || (have > 0 && above > 0));
        above += have;
      }
    }
  }
  return out;
}

export const OBS_SIZE = 149;

/** Everything player `seat` knows right now, with players counted from them. Port of coup/env.py. */
export function observe(st: State, seat: number): Uint8Array {
  const out = new Uint8Array(OBS_SIZE);
  const n = st[N], ph = st[PHASE];
  const rel = (p: number) => (((p - seat) % n) + n) % n;
  let i = 0;
  out[i + n - 2] = 1; i += 3;
  if (ph < 6) out[i + ph] = 1;
  i += 6;
  out[i] = +(st[TO_ACT] === seat); i += 1;
  out[i + rel(st[CUR])] = 1; i += 4;
  out[i + rel(st[TO_ACT])] = 1; i += 4;
  if (st[ACT] >= 0) out[i + st[ACT]] = 1;
  i += 7;
  if (st[TARGET] >= 0) out[i + rel(st[TARGET])] = 1;
  i += 4;
  if (st[BLOCKER] >= 0) out[i + rel(st[BLOCKER])] = 1;
  i += 4;
  if (st[BLOCK_ROLE] >= 0) out[i + st[BLOCK_ROLE]] = 1;
  i += 5;
  out[i] = st[RETURNS]; i += 1;
  out[i] = st[TURN]; i += 1;

  for (let r = 0; r < 5; r++) {
    const have = st[HAND + 5 * seat + r];
    let gone = 0;
    for (let p = 0; p < n; p++) gone += st[LOST + 5 * p + r];
    out[i + r] = have;
    out[i + 5 + r] = +(have > 0);
    out[i + 10 + r] = 3 - have - gone;
  }
  i += 15;

  for (let j = 0; j < n; j++) {
    const p = (seat + j) % n, coins = st[COINS + p];
    let left = 2;
    for (let r = 0; r < 5; r++) {
      left -= st[LOST + 5 * p + r];
      out[i + 6 + r] = st[LOST + 5 * p + r];
      out[i + 11 + r] = Math.min(st[CLAIMS + 5 * p + r], 9);
    }
    out[i] = +(left >= 1); out[i + 1] = +(left >= 2); out[i + 2] = coins;
    out[i + 3] = +(coins >= 3); out[i + 4] = +(coins >= 7); out[i + 5] = +(coins >= 10);
    i += 16;
  }
  i += 16 * (4 - n);

  const a = st[EV_ACTION];
  if (a >= 0) {
    const actor = st[EV_ACTOR];
    out[i + rel(actor)] = 1;
    const what = a < STEAL ? a : a < PASS ? K_STEAL + Math.floor((a - STEAL) / 3) : a < CARD ? a - PASS + 7 : a < EV_RETURN ? 13 : 14;
    out[i + 4 + what] = 1;
    if (a >= STEAL && a < PASS) out[i + 19 + rel(actor + ((a - STEAL) % 3) + 1)] = 1;
    if (st[EV_RESULT] > 0) {
      out[i + 23 + st[EV_RESULT] - 1] = 1;
      out[i + 25 + st[EV_ROLE]] = 1;
    }
  }
  return out;
}
