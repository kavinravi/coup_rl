/** Runs the trained bot. Same arithmetic as coup/model.py, on plain arrays so there is nothing to install. */
import { readFileSync } from "node:fs";
import { join } from "node:path";
import { OBS_SIZE } from "./engine";

type Layer = { w: Float32Array; b: Float32Array; rows: number; cols: number };

/** out = W x + b */
function affine(l: Layer, x: Float32Array): Float32Array {
  const { w, b, rows, cols } = l, out = new Float32Array(rows);
  for (let i = 0, k = 0; i < rows; i++) {
    let s = b[i];
    for (let j = 0; j < cols; j++) s += w[k++] * x[j];
    out[i] = s;
  }
  return out;
}

const relu = (x: Float32Array) => { for (let i = 0; i < x.length; i++) if (x[i] < 0) x[i] = 0; return x; };
const sigmoid = (x: number) => 1 / (1 + Math.exp(-x));

export class Net {
  readonly hidden: number;
  private scale: Float32Array;
  private enc1: Layer; private enc2: Layer; private inputs: Layer; private recurrent: Layer; private body: Layer; private policy: Layer;

  constructor(folder: string, name: string) {
    const meta = JSON.parse(readFileSync(join(folder, `${name}.json`), "utf8"));
    const raw = readFileSync(join(folder, `${name}.bin`));
    const all = new Float32Array(raw.buffer.slice(raw.byteOffset, raw.byteOffset + raw.byteLength));
    const get = (key: string) => {
      const t = meta.tensors[key];
      return all.subarray(t.at, t.at + t.shape.reduce((a: number, b: number) => a * b, 1));
    };
    const layer = (w: string, b: string): Layer => {
      const [rows, cols] = meta.tensors[w].shape;
      return { w: get(w), b: get(b), rows, cols };
    };
    this.hidden = meta.hidden;
    this.scale = Float32Array.from(meta.scale);
    if (this.scale.length !== OBS_SIZE) throw new Error("The bot's weights do not match this version of the rules");
    this.enc1 = layer("encode.0.weight", "encode.0.bias");
    this.enc2 = layer("encode.2.weight", "encode.2.bias");
    this.inputs = layer("memory.weight_ih_l0", "memory.bias_ih_l0");
    this.recurrent = layer("memory.weight_hh_l0", "memory.bias_hh_l0");
    this.body = layer("body.0.weight", "body.0.bias");
    this.policy = layer("policy.weight", "policy.bias");
  }

  /** One event: returns the features for `probabilities` and the new memory. */
  step(obs: Uint8Array, h: Float32Array): { feats: Float32Array; h: Float32Array } {
    const H = this.hidden, x = new Float32Array(OBS_SIZE);
    for (let i = 0; i < OBS_SIZE; i++) x[i] = obs[i] * this.scale[i];
    const z = relu(affine(this.enc2, relu(affine(this.enc1, x))));
    const a = affine(this.inputs, z), b = affine(this.recurrent, h), next = new Float32Array(H);
    for (let i = 0; i < H; i++) { // GRU gates, stacked reset | update | new
      const r = sigmoid(a[i] + b[i]), keep = sigmoid(a[H + i] + b[H + i]);
      next[i] = (1 - keep) * Math.tanh(a[2 * H + i] + r * b[2 * H + i]) + keep * h[i];
    }
    const feats = new Float32Array(2 * H);
    feats.set(z);
    feats.set(next, H);
    return { feats, h: next };
  }

  /** Chance of each move; illegal ones get 0. */
  probabilities(feats: Float32Array, mask: Uint8Array): Float64Array {
    const logits = affine(this.policy, relu(affine(this.body, feats)));
    let top = -Infinity, total = 0;
    for (let i = 0; i < logits.length; i++) if (mask[i] && logits[i] > top) top = logits[i];
    const p = new Float64Array(logits.length);
    for (let i = 0; i < p.length; i++) if (mask[i]) total += p[i] = Math.exp(logits[i] - top);
    return p.map((v) => v / total);
  }
}
