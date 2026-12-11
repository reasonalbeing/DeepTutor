import { describe, expect, it } from "vitest";

import type { ModuleInit, TopicDraft } from "@/lib/learning-api";
import {
  addRouteSection,
  normalizeRouteModules,
  removeRouteSection,
  routeDraftIssues,
  routeModulesPayload,
} from "@/components/space/learning/route-draft";

function chapter(overrides: Partial<ModuleInit> = {}): ModuleInit {
  return {
    id: "c1",
    name: "Chapter one",
    order: 0,
    knowledge_points: [
      { id: "kp1", name: "One", type: "concept", module_id: "c1" },
      { id: "kp2", name: "Two", type: "concept", module_id: "c1" },
    ],
    ...overrides,
  };
}

function draft(modules: ModuleInit[]): TopicDraft {
  return { description: "", modules };
}

describe("route draft: legacy chapters keep the flat payload", () => {
  it("wraps a chapter in one implicit section for the editor", () => {
    const [normalized] = normalizeRouteModules([chapter()]);

    expect(normalized.sections).toHaveLength(1);
    expect(normalized.sections?.[0].implicit).toBe(true);
    expect(normalized.sections?.[0].knowledge_points.map((point) => point.id)).toEqual([
      "kp1",
      "kp2",
    ]);
    expect(normalized.knowledge_points?.map((point) => point.id)).toEqual(["kp1", "kp2"]);
  });

  it("sends knowledge_points alone when the chapter was never split", () => {
    const [payload] = routeModulesPayload([chapter()]);

    expect(payload.sections).toBeUndefined();
    expect(payload.knowledge_points?.map((point) => point.id)).toEqual(["kp1", "kp2"]);
    // Undefined fields disappear from JSON, which is what the backend receives.
    expect(JSON.parse(JSON.stringify(payload))).not.toHaveProperty("sections");
  });

  it("adds a section without dropping the points already there", () => {
    const split = addRouteSection(draft([chapter()]), 0);
    const [chapterAfter] = normalizeRouteModules(split.modules);

    expect(chapterAfter.sections).toHaveLength(2);
    expect(chapterAfter.sections?.[0].implicit).toBe(false);
    expect(chapterAfter.sections?.[0].knowledge_points.map((point) => point.id)).toEqual([
      "kp1",
      "kp2",
    ]);
    expect(chapterAfter.sections?.[1].knowledge_points).toEqual([]);
  });

  it("never removes the last section", () => {
    const unSplit = removeRouteSection(draft([chapter()]), 0, 0);
    expect(normalizeRouteModules(unSplit.modules)[0].sections).toHaveLength(1);
  });

  it("sends sections alone once the chapter is split, with no double count", () => {
    const split = addRouteSection(draft([chapter()]), 0);
    const withPoint: TopicDraft = {
      ...split,
      modules: split.modules.map((module) => ({
        ...module,
        sections: module.sections?.map((section, index) =>
          index === 1
            ? {
                ...section,
                name: "Applications",
                knowledge_points: [
                  { id: "kp3", name: "Three", type: "concept", module_id: "c1" },
                ],
              }
            : { ...section, name: "Foundations" },
        ),
      })),
    };

    const [payload] = routeModulesPayload(withPoint.modules);

    expect(payload.sections?.map((section) => section.name)).toEqual([
      "Foundations",
      "Applications",
    ]);
    expect(payload.sections?.flatMap((section) => section.knowledge_points).map((point) => point.id)).toEqual([
      "kp1",
      "kp2",
      "kp3",
    ]);
    expect(payload.knowledge_points).toBeUndefined();
    expect(JSON.parse(JSON.stringify(payload))).not.toHaveProperty("knowledge_points");
  });
});

describe("route validation: sections", () => {
  it("accepts an unnamed implicit section but rejects a blank explicit one", () => {
    expect(routeDraftIssues(draft([chapter()]))).toEqual([]);

    const split = addRouteSection(draft([chapter()]), 0);
    const codes = routeDraftIssues(split).map((issue) => issue.code);
    expect(codes).toContain("blank_section");
  });

  it("rejects an explicit section with no points", () => {
    const split = addRouteSection(draft([chapter()]), 0);
    const named = {
      ...split,
      modules: split.modules.map((module) => ({
        ...module,
        sections: module.sections?.map((section) => ({ ...section, name: "Empty" })),
      })),
    };
    expect(routeDraftIssues(named).map((issue) => issue.code)).toContain(
      "no_section_points",
    );
  });
});
