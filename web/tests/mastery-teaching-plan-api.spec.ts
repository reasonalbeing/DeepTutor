import { beforeEach, describe, expect, it, vi } from "vitest";

/**
 * [local patch: P-055] The draft's plan must reach the save request untouched.
 *
 * The web app currently has no draft → confirm screen (`POST /topics/draft` is
 * not called from the UI), so this is the contract the eventual confirm step
 * has to honour: the object the draft returned is what `POST /topics` receives,
 * temporary keys and all — the backend re-keys it against the ids the save
 * assigns.
 */
const { apiFetch } = vi.hoisted(() => ({ apiFetch: vi.fn() }));

vi.mock("@/lib/api", () => ({
  apiUrl: (path: string) => path,
  apiFetch,
}));

import type { TeachingPlanPayload } from "@/lib/learning-api";
import { createMasteryTopic } from "@/lib/learning-api";

const draftPlan: TeachingPlanPayload = {
  overview: "Kernels from intuition to algebra.",
  strategy: "One idea per session.",
  assessment: ["Explain the kernel trick unaided."],
  completion: "Three kernel problems solved alone.",
  modules: { draft_m0: { strategy: "Start with the geometry", minutes: 90 } },
  points: {
    draft_m0_kp0: {
      summary: "Why no explicit feature map is needed.",
      depth: "apply",
      mastery_criteria: "Apply it to a curved boundary.",
      minutes: 20,
    },
  },
  version: 1,
  updated_at: 1765,
};

function sentBody(call: number): Record<string, unknown> {
  const init = apiFetch.mock.calls[call][1] as RequestInit;
  return JSON.parse(String(init.body)) as Record<string, unknown>;
}

describe("createMasteryTopic and the draft teaching plan", () => {
  beforeEach(() => {
    apiFetch.mockReset();
    apiFetch.mockResolvedValue({
      ok: true,
      json: async () => ({ path_id: "path-1", name: "Kernels" }),
    } as Response);
  });

  it("forwards the draft plan verbatim, keys unchanged", async () => {
    await createMasteryTopic({
      goal: "Learn kernels",
      sources: [],
      modules: [],
      teaching_plan: draftPlan,
    });

    expect(apiFetch.mock.calls[0][0]).toBe("/api/mastery-paths/topics");
    expect(sentBody(0).teaching_plan).toEqual(draftPlan);
    // Positional remapping depends on the draft's own ids surviving the trip.
    expect(
      Object.keys((sentBody(0).teaching_plan as TeachingPlanPayload).points ?? {}),
    ).toEqual(["draft_m0_kp0"]);
  });

  it("sends no plan key at all when the topic is created without one", async () => {
    await createMasteryTopic({
      goal: "Learn kernels",
      sources: [],
      modules: [],
    });

    expect("teaching_plan" in sentBody(0)).toBe(false);
  });
});
