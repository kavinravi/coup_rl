"use client";
/** The table as you see it from your chair. Draws whatever lib/table.ts says is where; knows no rules. */
import { Environment, useTexture } from "@react-three/drei";
import { Canvas, useFrame, useThree } from "@react-three/fiber";
import { Suspense, useEffect, useLayoutEffect, useMemo, useRef } from "react";
import * as THREE from "three";
import { rows, TREASURY, type Card, type Layout } from "@/lib/table";

export type SceneProps = {
  layout: Layout;
  seats: number;
  you: number;
  shown: { id: number; role: number } | null; // a card held up to prove a claim
  picked: number[]; // your cards you have selected
  onCard?: (id: number) => void;
  lobby: boolean; // before the game the table is bare, behind the sign-in sheet
  covered: number; // pixels the panel takes up at the bottom of a phone
  onReady: (up: boolean) => void;
};

const W = 0.63, H = 0.88, THICK = 0.014, TABLE = 4.05, MIDDLE = 0.85; // the table's radius, and how far its middle is towards you
const FACES = ["duke", "assassin", "captain", "ambassador", "contessa", "back"].map((n) => `/cards/${n}.webp`);
const calm = () => typeof window !== "undefined" && window.matchMedia("(prefers-reduced-motion: reduce)").matches;
/** Repeatable scatter, so nothing on the table jitters between frames. */
const rnd = (i: number, k = 0) => { const x = Math.sin(i * 127.1 + k * 311.7 + 7.3) * 43758.5453; return x - Math.floor(x); };

type Spot = [x: number, z: number];
/** Where things lie on the table. The next player sits on your left, as in a clockwise game. */
const PLANS = {
  wide: {
    seats: { 2: [[0, -1.7]], 3: [[-1.75, -1.6], [1.75, -1.6]], 4: [[-2.95, -1.25], [0, -1.7], [2.95, -1.25]] } as Record<number, Spot[]>,
    gap: 0.7, coins: [1.08, 0.24] as Spot, mine: [-2.05, 0.5] as Spot, lost: [-1.95, 1.75] as Spot,
    view: { width: 8.4, height: 5.7, z: 0.2 }, hand: { share: 0.32, y: 0.61 },
  },
  phone: {
    seats: { 2: [[0, -1.6]], 3: [[-0.95, -1.6], [0.95, -1.6]], 4: [[-1.25, -1.6], [0, -1.6], [1.25, -1.6]] } as Record<number, Spot[]>,
    gap: 0.44, coins: [-0.18, 0.74] as Spot, mine: [-1.5, 0.75] as Spot, lost: [-1.5, 1.9] as Spot,
    view: { width: 3.75, height: 7.6, z: 0.9 }, hand: { share: 0.178, y: 0.2 },
  },
};
type Plan = (typeof PLANS)["wide"];
/** A phone on its side: the wide table, drawn beside the panel rather than behind it. */
const SHORT: Plan = { ...PLANS.wide, view: { width: 7.6, height: 6.2, z: 0.12 }, hand: { share: 0.34, y: 0.6 } }, SIDE = 308;
/** Which plan fits the screen. The same sizes are in globals.css. */
const planFor = (w: number, h: number): Plan => (h <= 500 && w >= h ? SHORT : w > 820 ? PLANS.wide : PLANS.phone);
const spotOf = (plan: Plan, seat: number, p: SceneProps) => plan.seats[p.seats][((seat - p.you + p.seats) % p.seats) - 1];
const BANK = { deck: [-0.72, 0] as Spot, dish: [0.78, 0] as Spot };
const TILT = THREE.MathUtils.degToRad(60); // how steeply you look down

const FLAT = new THREE.Quaternion().setFromEuler(new THREE.Euler(-Math.PI / 2, 0, 0));
const FLIP = new THREE.Quaternion().setFromEuler(new THREE.Euler(0, Math.PI, 0));
const yaw = (a: number) => new THREE.Quaternion().setFromAxisAngle(new THREE.Vector3(0, 1, 0), a);

const cardShape = (() => {
  const s = new THREE.Shape(), r = 0.036, w = W / 2, h = H / 2;
  s.moveTo(-w + r, -h); s.lineTo(w - r, -h); s.quadraticCurveTo(w, -h, w, -h + r); s.lineTo(w, h - r); s.quadraticCurveTo(w, h, w - r, h);
  s.lineTo(-w + r, h); s.quadraticCurveTo(-w, h, -w, h - r); s.lineTo(-w, -h + r); s.quadraticCurveTo(-w, -h, -w + r, -h);
  return s;
})();
const faceGeometry = (() => {
  const g = new THREE.ShapeGeometry(cardShape, 6), p = g.attributes.position, uv = new Float32Array(p.count * 2);
  for (let i = 0; i < p.count; i++) { uv[2 * i] = p.getX(i) / W + 0.5; uv[2 * i + 1] = p.getY(i) / H + 0.5; }
  g.setAttribute("uv", new THREE.BufferAttribute(uv, 2));
  return g;
})();
const edgeGeometry = new THREE.ExtrudeGeometry(cardShape, { depth: THICK, bevelEnabled: false, curveSegments: 6 }).translate(0, 0, -THICK / 2);

type Shared = { hand: { d: number; x: number; y: number; gap: number } };

function CardMesh({ card, p, plan, place, count, shared, faces }: { card: Card; p: SceneProps; plan: Plan; place: number; count: number; shared: React.RefObject<Shared>; faces: THREE.Texture[] }) {
  const group = useRef<THREE.Group>(null!), face = useRef<THREE.MeshStandardMaterial>(null!);
  const { camera } = useThree();
  const mine = card.at === "held" && card.seat === p.you, isShown = p.shown?.id === card.id, picked = p.picked.includes(card.id);
  const role = isShown ? p.shown!.role : card.role;
  const lastRole = useRef(role);
  if (role !== null) lastRole.current = role;
  const move = useRef({ key: "", t: 1, wait: 0, pos: new THREE.Vector3(), q: new THREE.Quaternion(), ready: false });

  const target = () => {
    const pos = new THREE.Vector3(), q = new THREE.Quaternion();
    if (card.at === "deck") {
      pos.set(BANK.deck[0] + (rnd(card.id) - 0.5) * 0.03, THICK * (card.slot + 0.5), BANK.deck[1] + (rnd(card.id, 1) - 0.5) * 0.03);
      return { pos, q: yaw(0.06 + (rnd(card.id, 2) - 0.5) * 0.06).multiply(FLAT).multiply(FLIP) };
    }
    const me = card.seat === p.you, [x, z] = me ? plan.lost : spotOf(plan, card.seat, p);
    if (isShown) { // held up for the table to see
      pos.set(me ? 0 : x * 0.75, 1.5, me ? 0.9 : z * 0.55);
      return { pos, q: camera.quaternion.clone() };
    }
    if (mine) {
      const h = shared.current.hand, off = place - (count - 1) / 2;
      pos.set(h.x + off * h.gap, h.y - Math.abs(off) * 0.03 + (picked ? 0.16 : 0), -h.d + card.slot * 0.02);
      camera.updateMatrixWorld();
      return { pos: camera.localToWorld(pos), q: camera.quaternion.clone().multiply(new THREE.Quaternion().setFromEuler(new THREE.Euler(-0.1, 0, -off * 0.075))) };
    }
    // Everybody's cards lie in a row in front of them. A lost one is turned face up where it is.
    if (me) pos.set(x + card.slot * plan.gap, THICK * (card.slot + 1), z);
    else pos.set(x + (place - (count - 1) / 2) * Math.min(plan.gap, (plan.gap * 1.9) / Math.max(1, count - 1)), THICK * (place + 1), z);
    const flat = yaw((rnd(card.id, 3) - 0.5) * 0.08).multiply(FLAT);
    return { pos, q: card.role !== null ? flat : flat.multiply(FLIP) };
  };

  useFrame((_, dt) => {
    const m = move.current, g = group.current, to = target();
    const key = `${card.at}${card.seat}${card.at === "deck" ? "" : card.slot}${isShown}${card.role !== null && !mine}`;
    if (key !== m.key) {
      m.wait = m.ready && card.at === "held" && m.key.startsWith("deck") ? 0.09 * (card.slot * p.seats + ((card.seat - p.you + p.seats) % p.seats)) : 0;
      m.key = key; m.pos.copy(g.position); m.q.copy(g.quaternion); m.t = m.ready && !calm() ? 0 : 1; m.ready = true;
    }
    if (m.wait > 0) { m.wait -= dt; return; }
    m.t = Math.min(1, m.t + Math.min(dt, 0.05) / 0.62);
    const e = 1 - Math.pow(1 - m.t, 3);
    if (m.t >= 1) { // settled: follow small changes, such as picking a card up
      const k = 1 - Math.exp(-14 * dt);
      if (g.position.distanceToSquared(to.pos) > 4) g.position.copy(to.pos); else g.position.lerp(to.pos, k);
      g.quaternion.slerp(to.q, k);
    } else {
      g.position.lerpVectors(m.pos, to.pos, e).y += Math.sin(Math.PI * e) * 0.55;
      g.quaternion.slerpQuaternions(m.q, to.q, e);
    }
  });

  const click = mine && p.onCard ? { onClick: (e: { stopPropagation(): void }) => { e.stopPropagation(); p.onCard!(card.id); }, onPointerOver: () => { document.body.style.cursor = "pointer"; }, onPointerOut: () => { document.body.style.cursor = ""; } } : {};
  const dim = p.onCard && mine && p.picked.length > 0 && !picked ? 0.62 : 1;
  return (
    <group ref={group} {...click}>
      <mesh geometry={edgeGeometry} castShadow={!mine}><meshStandardMaterial color="#e4d8bd" roughness={0.9} /></mesh>
      <mesh geometry={faceGeometry} position-z={THICK / 2 + 0.0008}>
        <meshStandardMaterial ref={face} map={lastRole.current === null ? faces[5] : faces[lastRole.current]} roughness={0.42} envMapIntensity={0.5}
          emissive="#ffffff" emissiveMap={lastRole.current === null ? faces[5] : faces[lastRole.current]} emissiveIntensity={mine || isShown ? 0.62 * dim : 0.12} color={mine ? new THREE.Color(dim, dim, dim) : "#fff"} />
      </mesh>
      <mesh geometry={faceGeometry} position-z={-THICK / 2 - 0.0008} rotation-y={Math.PI}><meshStandardMaterial map={faces[5]} roughness={0.45} envMapIntensity={0.5} /></mesh>
    </group>
  );
}

/** A struck coin: crown in the middle, beads around the rim. Used for height as well as colour. */
function coinFace(): THREE.CanvasTexture {
  const c = document.createElement("canvas"); c.width = c.height = 256;
  const g = c.getContext("2d")!;
  g.fillStyle = "#8a8a8a"; g.fillRect(0, 0, 256, 256);
  g.lineWidth = 13; g.strokeStyle = "#fff"; g.beginPath(); g.arc(128, 128, 118, 0, 7); g.stroke();
  g.fillStyle = "#eee";
  for (let i = 0; i < 40; i++) { const a = (i / 40) * Math.PI * 2; g.beginPath(); g.arc(128 + Math.cos(a) * 101, 128 + Math.sin(a) * 101, 4, 0, 7); g.fill(); }
  g.translate(128 - 58, 128 - 60); g.scale(1.82, 1.82); g.fillStyle = "#fff"; g.fill(new Path2D("M8 46 5 20l14 11L32 10l13 21 14-11-3 26z")); g.fillRect(10, 50, 44, 6);
  const t = new THREE.CanvasTexture(c); t.anisotropy = 8;
  return t;
}

const HEAP = (() => { // a loose heap in the dish: rings of coins, layer on layer
  const spots: [number, number, number, number, number][] = [];
  for (const [layer, rings] of [[1, 6, 11], [1, 6, 9], [1, 6], [4], [2]].entries()) for (const [r, n] of rings.entries()) for (let i = 0; i < n; i++) {
    const k = spots.length, a = (i / n) * Math.PI * 2 + rnd(k) * 0.5 + layer, d = rings.length === 1 ? 0.16 : r * 0.3 + (rnd(k, 1) - 0.5) * 0.07;
    spots.push([Math.cos(a) * d, 0.075 + layer * 0.042 + rnd(k, 2) * 0.012, Math.sin(a) * d, (rnd(k, 3) - 0.5) * 0.3, (rnd(k, 4) - 0.5) * 0.3]);
  }
  return spots;
})();

function Coins({ p, plan }: { p: SceneProps; plan: Plan }) {
  const mesh = useRef<THREE.InstancedMesh>(null!);
  const n = p.layout.coins.length;
  const face = useMemo(coinFace, []);
  const s = useRef(Array.from({ length: n }, () => ({ key: "", t: 1, wait: 0, from: new THREE.Vector3(), at: new THREE.Vector3(), ready: false })));
  const place = useMemo(() => {
    const seen = new Map<number, number>();
    return p.layout.coins.map((owner) => { const k = seen.get(owner) ?? 0; seen.set(owner, k + 1); return { owner, k }; });
  }, [p.layout.coins]);
  const m4 = useMemo(() => new THREE.Matrix4(), []), q = useMemo(() => new THREE.Quaternion(), []), one = useMemo(() => new THREE.Vector3(1, 1, 1), []), eu = useMemo(() => new THREE.Euler(), []);

  useFrame((_, dt) => {
    let moving = 0;
    place.forEach(({ owner, k }, i) => {
      const c = s.current[i], to = new THREE.Vector3();
      let tx = 0, tz = 0;
      if (owner === TREASURY) {
        const h = HEAP[k % HEAP.length];
        to.set(BANK.dish[0] + h[0], h[1], BANK.dish[1] + h[2]); tx = h[3]; tz = h[4];
      } else {
        const pile = Math.floor(k / 5), [x, z] = owner === p.you ? plan.mine : spotOf(plan, owner, p).map((v, j) => v + plan.coins[j]);
        const base = new THREE.Vector3(x + (pile % 2) * 0.4, 0, z - Math.floor(pile / 2) * 0.4);
        to.copy(base).add(new THREE.Vector3((rnd(i, 5) - 0.5) * 0.035, 0.022 + (k % 5) * 0.042, (rnd(i, 6) - 0.5) * 0.035));
      }
      const key = `${owner}:${k}`;
      if (key !== c.key) { c.wait = c.ready ? moving++ * 0.07 : 0; c.key = key; c.from.copy(c.at); c.t = c.ready && !calm() ? 0 : 1; c.ready = true; }
      if (c.wait > 0) c.wait -= dt;
      else {
        c.t = Math.min(1, c.t + Math.min(dt, 0.05) / 0.5);
        const e = c.t * c.t * (3 - 2 * c.t);
        c.at.lerpVectors(c.from, to, e);
        c.at.y += Math.sin(Math.PI * c.t) * Math.min(0.7, c.from.distanceTo(to) * 0.28);
      }
      const spin = Math.sin(Math.PI * c.t) * 0.8;
      m4.compose(c.at, q.setFromEuler(eu.set(tx + spin, rnd(i, 7) * 6.28, tz)), one);
      mesh.current.setMatrixAt(i, m4);
    });
    mesh.current.instanceMatrix.needsUpdate = true;
  });

  return (
    <instancedMesh ref={mesh} args={[undefined, undefined, n]} castShadow receiveShadow frustumCulled={false}>
      <cylinderGeometry args={[0.17, 0.17, 0.038, 40]} />
      <meshStandardMaterial attach="material-0" color="#b98d3f" metalness={1} roughness={0.38} />
      <meshStandardMaterial attach="material-1" color="#d2a653" metalness={1} roughness={0.3} bumpMap={face} bumpScale={3} />
      <meshStandardMaterial attach="material-2" color="#d2a653" metalness={1} roughness={0.3} bumpMap={face} bumpScale={3} />
    </instancedMesh>
  );
}

function Furniture({ bare }: { bare: boolean }) {
  const [map, normalMap, roughnessMap] = useTexture(["/table/wood.webp", "/table/wood-normal.webp", "/table/wood-rough.webp"]);
  useLayoutEffect(() => {
    for (const t of [map, normalMap, roughnessMap]) { t.wrapS = t.wrapT = THREE.RepeatWrapping; t.repeat.set(1.5, 1.5); t.anisotropy = 12; t.needsUpdate = true; }
    map.colorSpace = THREE.SRGBColorSpace;
  }, [map, normalMap, roughnessMap]);
  const rim = useMemo(() => new THREE.LatheGeometry([[TABLE - 0.02, 0], [TABLE + 0.06, 0.005], [TABLE + 0.12, -0.05], [TABLE + 0.13, -0.16], [TABLE + 0.04, -0.26], [TABLE - 0.3, -0.3]].map(([x, y]) => new THREE.Vector2(x, y)), 128), []);
  const dish = useMemo(() => new THREE.LatheGeometry([[0, 0.02], [0.66, 0.02], [0.84, 0.05], [0.96, 0.13], [1.0, 0.15], [1.02, 0.14], [0.98, 0.1], [0.86, 0.01], [0, 0.0]].map(([x, y]) => new THREE.Vector2(x, y)), 72), []);
  return (
    <>
      <mesh geometry={rim} position-z={MIDDLE}><meshStandardMaterial color="#4a2c19" roughness={0.42} envMapIntensity={0.8} side={THREE.DoubleSide} /></mesh>
      <mesh rotation-x={-Math.PI / 2} position-z={MIDDLE} receiveShadow><circleGeometry args={[TABLE, 128]} /><meshStandardMaterial map={map} normalMap={normalMap} roughnessMap={roughnessMap} color="#c9a88a" envMapIntensity={0.55} /></mesh>
      <mesh geometry={dish} position={[BANK.dish[0], 0, BANK.dish[1]]} visible={!bare} castShadow receiveShadow><meshStandardMaterial color="#8d8478" metalness={0.95} roughness={0.42} side={THREE.DoubleSide} /></mesh>
    </>
  );
}

/** Fits the table to the screen and tells the page where to put the nameplates and speech bubbles. */
function Eyes({ p, plan, shared }: { p: SceneProps; plan: Plan; shared: React.RefObject<Shared> }) {
  const { camera, size, gl } = useThree();
  useFrame(() => {
    const cam = camera as THREE.PerspectiveCamera, w = size.width, h = size.height, half = Math.tan(THREE.MathUtils.degToRad(cam.fov / 2));
    const room = plan === SHORT ? w - SIDE : w, far = Math.max(plan.view.height, (plan.view.width * h) / room) / (2 * half);
    if (room < w) cam.setViewOffset(w, h, SIDE / 2, 0, w, h); else if (cam.view?.enabled) cam.clearViewOffset();
    cam.position.set(0, Math.sin(TILT) * far, plan.view.z + Math.cos(TILT) * far);
    cam.lookAt(0, 0, plan.view.z);
    cam.updateMatrixWorld();

    // On a wide screen the hand stays between the log and the panel (their widths are in globals.css); on a phone it has the full width.
    const d = H / (plan.hand.share * 2 * half), unit = (2 * half * d) / h, side = plan === PLANS.wide;
    const mine = p.layout.cards.filter((c) => c.seat === p.you), count = mine.filter((c) => c.at === "held").length;
    const edge = Math.max(20, w / 2 - 760), left = (plan === SHORT ? room * 0.04 : side ? edge + Math.min(310, w * 0.21) + 12 : w * 0.07) + (count > 1 && mine.length > count ? room * (side ? 0.09 : 0.16) : 0);
    const right = plan === SHORT ? room * 0.98 : side ? w - edge - Math.max(330, Math.min(436, w * 0.33)) - 16 : w * 0.93;
    const gap = Math.min(0.655, ((right - left) * unit - W) / Math.max(1, count - 1)), reach = (gap * (count - 1) + W) / 2;
    const x = THREE.MathUtils.clamp(0, (left - room / 2) * unit + reach, Math.max((left - room / 2) * unit + reach, (right - room / 2) * unit - reach));
    // On an upright phone the panel comes up from the bottom, and your cards move up to stay in sight, but never over the other players'.
    const top = h - 8 - p.covered, tall = plan.hand.share * h, up = plan === PLANS.phone && p.covered > 0;
    const theirs = ((1 - new THREE.Vector3(0, 0, plan.seats[2][0][1] + H / 2).project(cam).y) / 2) * h;
    const at = up ? Math.max(theirs + tall / 2 + 6, Math.min(((1 + plan.hand.y) / 2) * h, top - tall / 2 - 8)) : ((1 + plan.hand.y) / 2) * h;
    shared.current.hand = { d, x, y: (h / 2 - at) * unit, gap };

    const root = gl.domElement.closest<HTMLElement>("[data-table]");
    if (!root) return;
    const put = (name: string, x: number, z: number, lowest = h) => {
      const v = new THREE.Vector3(x, 0, z).project(cam);
      root.style.setProperty(`--${name}-x`, `${((v.x + 1) / 2) * w}px`); root.style.setProperty(`--${name}-y`, `${Math.min(lowest, ((1 - v.y) / 2) * h)}px`);
    };
    put("own", plan.mine[0] + 0.1, plan.mine[1] + 0.44, plan === PLANS.phone && count > 2 ? at - tall / 2 - 26 : up ? top - 26 : h); // clear of a full hand
    for (let rel = 1; rel < p.seats; rel++) {
      const seat = (p.you + rel) % p.seats, [sx, sz] = spotOf(plan, seat, p);
      put(`plate-${seat}`, sx, sz - 0.78); put(`speech-${seat}`, sx, sz + 0.56);
    }
  });
  return null;
}

function World(p: SceneProps) {
  const shared = useRef<Shared>({ hand: { d: 3, x: 0, y: -1, gap: 0.5 } });
  const faces = useTexture(FACES);
  useLayoutEffect(() => { for (const t of faces) { t.colorSpace = THREE.SRGBColorSpace; t.anisotropy = 12; t.needsUpdate = true; } }, [faces]);
  const { width, height } = useThree((s) => s.size), plan = planFor(width, height), { onReady } = p;
  useEffect(() => { onReady(true); return () => onReady(false); }, [onReady]);
  const row = useMemo(() => rows(p.layout, p.you), [p.layout, p.you]);
  return (
    <>
      <Eyes p={p} plan={plan} shared={shared} />
      <Furniture bare={p.lobby} />
      <group visible={!p.lobby}>
        <Coins p={p} plan={plan} />
        {p.layout.cards.map((c) => <CardMesh key={c.id} card={c} p={p} plan={plan} place={row.get(c.id)?.place ?? 0} count={row.get(c.id)?.count ?? 1} shared={shared} faces={faces} />)}
      </group>
    </>
  );
}

export default function Scene(p: SceneProps) {
  useEffect(() => () => { document.body.style.cursor = ""; }, []);
  return (
    <Canvas shadows="percentage" dpr={[1, 1.8]} camera={{ fov: 42, near: 0.1, far: 60 }} gl={{ antialias: true }} aria-hidden>
      <color attach="background" args={["#0d0805"]} />
      <Suspense fallback={null}>
        <Environment files="/table/room.hdr" environmentIntensity={0.42} />
        <World {...p} />
      </Suspense>
      <spotLight position={[0.4, 8.5, 0.6]} angle={0.72} penumbra={0.85} intensity={210} color="#ffd9a0" castShadow shadow-mapSize={[2048, 2048]} shadow-bias={-0.0002} shadow-normalBias={0.02} />
      <pointLight position={[-4, 3.5, 4]} intensity={9} color="#ffb870" />
    </Canvas>
  );
}
