import React from "react";
import { act, cleanup, render, waitFor } from "@testing-library/react";
import { afterEach, beforeEach, expect, it, vi } from "vitest";

const mock = vi.hoisted(() => ({
  snapshot: vi.fn(),
  options: vi.fn(),
}));

vi.mock("@/lib/settings-snapshot", () => ({
  fetchSettingsSnapshot: (...args: unknown[]) => mock.snapshot(...args),
}));
vi.mock("@/lib/llm-options", () => ({
  listLLMOptions: (...args: unknown[]) => mock.options(...args),
}));

import {
  CapabilityAccessProvider,
  useCapabilityAccess,
} from "@/components/access/CapabilityAccessContext";

function Probe() {
  const { isAdmin } = useCapabilityAccess();
  return <div data-testid="admin">{String(isAdmin)}</div>;
}

function renderProvider() {
  return render(
    <CapabilityAccessProvider>
      <Probe />
    </CapabilityAccessProvider>,
  );
}

beforeEach(() => {
  mock.snapshot.mockReset();
  mock.options.mockReset().mockResolvedValue({ options: [] });
  Object.defineProperty(document, "visibilityState", {
    configurable: true,
    value: "visible",
  });
});

afterEach(cleanup);

it("dedupes focus + visibilitychange in one turn into a single forced probe", async () => {
  let releaseMount!: (value: unknown) => void;
  mock.snapshot
    .mockImplementationOnce(() => new Promise((resolve) => { releaseMount = resolve; }))
    .mockResolvedValue({ catalog: { services: {} } });

  renderProvider();
  expect(mock.snapshot).toHaveBeenCalledTimes(1);

  await act(async () => {
    releaseMount({ catalog: { services: {} } });
  });

  await act(async () => {
    window.dispatchEvent(new Event("focus"));
    document.dispatchEvent(new Event("visibilitychange"));
  });

  await waitFor(() => expect(mock.snapshot).toHaveBeenCalledTimes(2));
  expect(mock.snapshot).toHaveBeenNthCalledWith(2, { forceFresh: true });
});

it("forces a fresh probe even while the mount request is still pending", async () => {
  let releaseMount!: (value: unknown) => void;
  mock.snapshot
    .mockImplementationOnce(() => new Promise((resolve) => { releaseMount = resolve; }))
    .mockResolvedValue({ catalog: { updated: true } });

  renderProvider();
  expect(mock.snapshot).toHaveBeenCalledTimes(1);

  await act(async () => {
    window.dispatchEvent(new Event("focus"));
  });

  await waitFor(() => expect(mock.snapshot).toHaveBeenCalledTimes(2));
  expect(mock.snapshot).toHaveBeenNthCalledWith(2, { forceFresh: true });

  // Resolving the stale mount request must not cancel or replace the probe.
  await act(async () => {
    releaseMount({ catalog: { stale: true } });
  });
});
