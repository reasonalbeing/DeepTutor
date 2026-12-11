import { readFileSync } from "node:fs";
import path from "node:path";
import { beforeEach, expect, it, vi } from "vitest";

vi.mock("@/lib/api", () => ({
  apiFetch: vi.fn(),
  apiUrl: (url: string) => url,
}));

import { apiFetch } from "@/lib/api";
import { fetchSettingsSnapshot } from "@/lib/settings-snapshot";

const fetchMock = vi.mocked(apiFetch);

function response(body: unknown, ok = true): Response {
  return new Response(JSON.stringify(body), { status: ok ? 200 : 500 });
}

beforeEach(() => {
  fetchMock.mockReset();
});

it("shares one fetch between ordinary reads issued in the same event turn", async () => {
  let release!: (value: Response) => void;
  fetchMock.mockImplementationOnce(
    () => new Promise<Response>((resolve) => { release = resolve; }),
  );

  const capabilityProbe = fetchSettingsSnapshot();
  const voiceProbe = fetchSettingsSnapshot();

  expect(capabilityProbe).toBe(voiceProbe);
  expect(fetchMock).toHaveBeenCalledTimes(1);
  expect(fetchMock).toHaveBeenCalledWith("/api/settings");

  release(response({ catalog: { services: {} }, ui: { voice_autoplay: true } }));
  const [first, second] = await Promise.all([capabilityProbe, voiceProbe]);
  expect(first).toBe(second);
  expect(first?.catalog).toBeDefined();
  expect(first?.ui?.voice_autoplay).toBe(true);
});

it("forceFresh bypasses a pending ordinary request and cannot be cleared by it", async () => {
  let releaseOrdinary!: (value: Response) => void;
  let releaseFresh!: (value: Response) => void;
  fetchMock
    .mockImplementationOnce(
      () => new Promise<Response>((resolve) => { releaseOrdinary = resolve; }),
    )
    .mockImplementationOnce(
      () => new Promise<Response>((resolve) => { releaseFresh = resolve; }),
    );

  const ordinary = fetchSettingsSnapshot();
  const fresh = fetchSettingsSnapshot({ forceFresh: true });
  expect(fetchMock).toHaveBeenCalledTimes(2);
  expect(fresh).not.toBe(ordinary);

  // The superseded request settles first; its finally must leave the fresh
  // slot intact, so a later ordinary caller still joins the fresh probe.
  releaseOrdinary(response({ catalog: { stale: true } }));
  await ordinary;
  expect(fetchSettingsSnapshot()).toBe(fresh);

  releaseFresh(response({ catalog: { fresh: true } }));
  expect((await fresh)?.catalog).toEqual({ fresh: true });

  // Once the focused probe settles, the slot is empty: the next call re-reads.
  fetchMock.mockResolvedValueOnce(response({ catalog: { later: true } }));
  expect((await fetchSettingsSnapshot())?.catalog).toEqual({ later: true });
  expect(fetchMock).toHaveBeenCalledTimes(3);
});

it("concurrent forced probes dedupe to a single request", async () => {
  let release!: (value: Response) => void;
  fetchMock.mockImplementationOnce(
    () => new Promise<Response>((resolve) => { release = resolve; }),
  );

  const first = fetchSettingsSnapshot({ forceFresh: true });
  const second = fetchSettingsSnapshot({ forceFresh: true });
  expect(first).toBe(second);
  expect(fetchMock).toHaveBeenCalledTimes(1);

  release(response({ catalog: { ok: true } }));
  await Promise.all([first, second]);
});

it("reflects updated content across separate responses", async () => {
  fetchMock
    .mockResolvedValueOnce(response({ ui: { voice_autoplay: false } }))
    .mockResolvedValueOnce(response({ ui: { voice_autoplay: true } }));

  const before = await fetchSettingsSnapshot();
  const after = await fetchSettingsSnapshot({ forceFresh: true });

  expect(before?.ui?.voice_autoplay).toBe(false);
  expect(after?.ui?.voice_autoplay).toBe(true);
  expect(fetchMock).toHaveBeenCalledTimes(2);
});

it("re-requests after settlement instead of reusing resolved data", async () => {
  fetchMock.mockImplementation(() => Promise.resolve(response({ ui: {} })));

  const first = await fetchSettingsSnapshot();
  const second = await fetchSettingsSnapshot();

  expect(fetchMock).toHaveBeenCalledTimes(2);
  expect(first).not.toBe(second);
});

it("preserves the non-200 fallback and allows retry after rejection", async () => {
  fetchMock.mockResolvedValueOnce(response({}, false));
  expect(await fetchSettingsSnapshot()).toBeNull();

  fetchMock
    .mockRejectedValueOnce(new Error("network down"))
    .mockResolvedValueOnce(response({ catalog: { ok: true } }));

  await expect(fetchSettingsSnapshot()).rejects.toThrow("network down");
  expect((await fetchSettingsSnapshot())?.catalog).toEqual({ ok: true });
  expect(fetchMock).toHaveBeenCalledTimes(3);
});

it("routes both call sites through the shared helper with focus forcing", () => {
  const read = (file: string) =>
    readFileSync(path.resolve(process.cwd(), file), "utf8");
  const capability = read("components/access/CapabilityAccessContext.tsx");
  const voice = read("hooks/useVoiceAutoplay.ts");

  for (const source of [capability, voice]) {
    expect(source).toMatch(/fetchSettingsSnapshot/);
    expect(source).not.toMatch(/apiFetch\(apiUrl\("\/api\/settings"\)\)/);
  }
  expect(capability).toMatch(/fetchSettingsSnapshot\(\{ forceFresh \}\)/);
  expect(capability).toMatch(/focusProbe\.current/);
  expect(voice).toMatch(/payload\?\.ui\?\.voice_autoplay/);
});
