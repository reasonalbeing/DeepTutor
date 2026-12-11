import { describe, expect, it } from "vitest";

import type { BoardModule, MapKnowledgePoint, MapModule } from "@/lib/learning-api";
import {
  boardSections,
  firstUnmasteredPoint,
  outlineChapters,
  outlineLocationOf,
  outlineProgress,
} from "@/lib/mastery-outline";

function point(
  id: string,
  name: string,
  status: MapKnowledgePoint["status"] = "new",
): MapKnowledgePoint {
  return {
    id,
    name,
    type: "concept",
    prerequisite_ids: [],
    topic_source_ids: [],
    status,
    mastery: status === "mastered" ? 1 : 0,
    mastery_source: "",
    override_note: "",
  };
}

function chapter(overrides: Partial<MapModule> = {}): MapModule {
  return {
    id: "c1",
    name: "Chapter one",
    objective: "",
    order: 0,
    mastered: 0,
    total: 0,
    knowledge_points: [],
    ...overrides,
  };
}

describe("outlineChapters: chapter → section → knowledge point", () => {
  it("wraps a legacy chapter in one implicit section, keeping order and status", () => {
    const legacy = chapter({
      mastered: 2,
      total: 3,
      knowledge_points: [
        point("kp1", "One", "mastered"),
        point("kp2", "Two", "learning"),
        point("kp3", "Three", "mastered"),
      ],
    });

    const [outline] = outlineChapters({ modules: [legacy] });

    expect(outline.sections).toHaveLength(1);
    expect(outline.sections[0].implicit).toBe(true);
    expect(outline.sections[0].knowledge_points.map((entry) => entry.id)).toEqual([
      "kp1",
      "kp2",
      "kp3",
    ]);
    // Progress is summed from the points, never copied from the chapter total.
    expect(outline.mastered).toBe(2);
    expect(outline.total).toBe(3);
    expect(outline.sections[0].mastered).toBe(2);
    expect(outline.sections[0].total).toBe(3);
  });

  it("reads explicit sections and keeps every point individually addressable", () => {
    const split = chapter({
      // The chapter's stored counts disagree on purpose: readers must sum the
      // points instead of trusting a cached number.
      mastered: 99,
      total: 99,
      knowledge_points: [point("kp1", "One", "mastered")],
      sections: [
        {
          id: "s1",
          name: "Foundations",
          order: 0,
          knowledge_points: [point("kp1", "One", "mastered"), point("kp2", "Two")],
        },
        {
          id: "s2",
          name: "Applications",
          order: 1,
          knowledge_points: [point("kp3", "Three", "learning")],
        },
      ],
    });

    const [outline] = outlineChapters({ modules: [split] });

    expect(outline.sections.map((section) => section.name)).toEqual([
      "Foundations",
      "Applications",
    ]);
    expect(outline.sections.map((section) => section.implicit)).toEqual([false, false]);
    expect(outline.sections[0].knowledge_points.map((entry) => entry.name)).toEqual([
      "One",
      "Two",
    ]);
    expect(outline.mastered).toBe(1);
    expect(outline.total).toBe(3);
    expect(outline.sections[1].mastered).toBe(0);
    expect(outline.sections[1].total).toBe(1);
  });

  it("folds chapter-level strays into a trailing section instead of dropping them", () => {
    const mixed = chapter({
      knowledge_points: [point("kp1", "One"), point("kp9", "Stray")],
      sections: [
        {
          id: "s1",
          name: "Foundations",
          order: 0,
          knowledge_points: [point("kp1", "One")],
        },
      ],
    });

    const [outline] = outlineChapters({ modules: [mixed] });

    expect(outline.sections).toHaveLength(2);
    expect(outline.sections[1].knowledge_points.map((entry) => entry.id)).toEqual(["kp9"]);
    expect(outline.total).toBe(2);
  });

  it("finds a point with its chapter and section, and the first unmastered point", () => {
    const modules: MapModule[] = [
      chapter({
        id: "c1",
        sections: [
          {
            id: "s1",
            name: "Foundations",
            order: 0,
            knowledge_points: [point("kp1", "One", "mastered")],
          },
        ],
      }),
      chapter({
        id: "c2",
        order: 1,
        sections: [
          {
            id: "s2",
            name: "Applications",
            order: 0,
            knowledge_points: [point("kp2", "Two")],
          },
        ],
      }),
    ];

    const chapters = outlineChapters({ modules });
    const location = outlineLocationOf(chapters, "kp2");

    expect(location?.chapter.id).toBe("c2");
    expect(location?.section.name).toBe("Applications");
    expect(firstUnmasteredPoint(chapters)?.id).toBe("kp2");
  });

  it("sums progress without inventing a gate", () => {
    expect(outlineProgress([point("a", "A", "mastered"), point("b", "B", "learning")])).toEqual({
      mastered: 1,
      total: 2,
    });
  });
});

describe("boardSections: cards grouped by section", () => {
  function card(id: string, name: string, extra: Record<string, unknown> = {}) {
    return {
      id,
      name,
      type: "concept",
      module_id: "c1",
      module_name: "Chapter one",
      status: "new" as const,
      mastery_level: 0,
      next_review_at: null,
      position: { column: 0, row: 0 },
      ...extra,
    };
  }

  function board(overrides: Partial<BoardModule> = {}): BoardModule {
    return {
      id: "c1",
      name: "Chapter one",
      order: 0,
      mastered: 0,
      total: 0,
      cards: [],
      ...overrides,
    };
  }

  it("keeps a legacy board flat in one implicit section", () => {
    const sections = boardSections(
      board({ cards: [card("kp1", "One"), card("kp2", "Two", { status: "mastered" })] }),
    );

    expect(sections).toHaveLength(1);
    expect(sections[0].implicit).toBe(true);
    expect(sections[0].cards.map((entry) => entry.id)).toEqual(["kp1", "kp2"]);
    expect(sections[0].mastered).toBe(1);
    expect(sections[0].total).toBe(2);
  });

  it("groups split cards under their section names and counts each card once", () => {
    const sections = boardSections(
      board({
        cards: [
          card("kp1", "One", { section_id: "s1", section_name: "Foundations" }),
          card("kp2", "Two", {
            section_id: "s2",
            section_name: "Applications",
            status: "mastered",
          }),
          card("kp3", "Three", { section_id: "s1", section_name: "Foundations" }),
        ],
      }),
    );

    expect(sections.map((section) => section.name)).toEqual([
      "Foundations",
      "Applications",
    ]);
    const foundations = sections.find((section) => section.name === "Foundations");
    expect(foundations?.cards.map((entry) => entry.id)).toEqual(["kp1", "kp3"]);
    expect(sections.reduce((sum, section) => sum + section.cards.length, 0)).toBe(3);
  });
});
