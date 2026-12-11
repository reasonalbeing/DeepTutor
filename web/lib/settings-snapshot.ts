import { apiFetch, apiUrl } from "@/lib/api";

export interface SettingsSnapshot {
  catalog?: unknown;
  ui?: { voice_autoplay?: boolean } & Record<string, unknown>;
}

export interface FetchSettingsOptions {
  /** Start a new GET even when an ordinary probe is still in flight. */
  forceFresh?: boolean;
}

interface InFlightEntry {
  promise: Promise<SettingsSnapshot | null>;
  fresh: boolean;
}

let inFlight: InFlightEntry | null = null;

function loadSettingsSnapshot(): Promise<SettingsSnapshot | null> {
  // [local patch: P-021] Shared GET /api/settings for capability + voice probes.
  // Non-200 resolves to null so each caller keeps its original fallback
  // semantics; network/JSON failures still reject.
  return apiFetch(apiUrl("/api/settings")).then(async (res) =>
    res.ok ? ((await res.json()) as SettingsSnapshot) : null,
  );
}

/**
 * [local patch: P-021]
 * Coalesce concurrent /api/settings reads issued in the same event turn
 * (workspace layout + chat mount together). Only the in-flight Promise is
 * retained — no TTL and no resolved-data cache — so the next settled probe
 * always performs a fresh GET and observes mid-session grant changes.
 *
 * A focus/visibility re-probe passes `forceFresh`: it never joins an older
 * ordinary request, and its slot replacement is identity-guarded so the old
 * request's `finally` cannot clear the newer one.
 */
export function fetchSettingsSnapshot(
  options: FetchSettingsOptions = {},
): Promise<SettingsSnapshot | null> {
  const forceFresh = options.forceFresh === true;
  if (inFlight && (!forceFresh || inFlight.fresh)) return inFlight.promise;

  const promise = loadSettingsSnapshot();
  const entry: InFlightEntry = { promise, fresh: forceFresh };
  inFlight = entry;
  void promise
    .finally(() => {
      // A superseded request must not clear the probe that replaced it.
      if (inFlight === entry) inFlight = null;
    })
    .catch(() => {});
  return promise;
}
