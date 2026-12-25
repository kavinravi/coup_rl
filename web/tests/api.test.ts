import { beforeEach, expect, it, vi } from "vitest";

const ana = { id: "00000000-0000-4000-8000-00000000000a", name: "Ana" }, ben = { id: "00000000-0000-4000-8000-00000000000b", name: "Ben" };
let disk: Record<string, string>;
const storage = { getItem: (k: string) => disk[k] ?? null, setItem: (k: string, v: string) => { disk[k] = v; }, removeItem: (k: string) => { delete disk[k]; } };
/** A freshly loaded page. Pages in one browser share the same storage. */
const page = async () => { vi.resetModules(); return import("../lib/api"); };
beforeEach(() => { disk = {}; vi.stubGlobal("localStorage", storage); });

it("remembers you the next time you visit", async () => {
  (await page()).remember(ana);
  expect((await page()).remembered()).toEqual(ana);
});

it("keeps playing as you when someone else signs in from another tab", async () => {
  const one = await page(); one.remember(ana);
  const two = await page(); two.remember(ben);
  expect(one.remembered()).toEqual(ana);
  two.remember(null);
  expect(one.remembered()).toEqual(ana);
});

it("still signs you in when the browser blocks storage", async () => {
  vi.stubGlobal("localStorage", new Proxy({}, { get() { throw new Error("denied"); } }));
  const { remember, remembered } = await page();
  expect(remembered()).toBeNull();
  remember(ana);
  expect(remembered()).toEqual(ana);
});

it("ignores a damaged memory", async () => {
  for (const junk of ["", "{", "5", "null", '"x"', "{}", '{"id":5}', '{"id":"é\\n"}', "[]"]) {
    disk["coup.player"] = junk;
    expect((await page()).remembered(), junk).toBeNull();
  }
});
