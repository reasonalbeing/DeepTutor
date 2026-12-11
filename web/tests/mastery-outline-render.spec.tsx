import { fireEvent, render, screen } from "@testing-library/react";
import { describe, expect, it } from "vitest";

import { LearningBoard } from "@/components/space/learning/LearningBoard";
import { ModuleOutline } from "@/components/space/learning/ModuleOutline";
import { StudyOutline } from "@/components/space/learning/StudyOutline";
import { initI18n } from "@/i18n/init";
import type {
  BoardModule,
  MapKnowledgePoint,
  MasteryTopic,
  MapModule,
} from "@/lib/learning-api";

initI18n("en");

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
    objective: "What this chapter delivers.",
    order: 0,
    mastered: 0,
    total: 0,
    knowledge_points: [],
    ...overrides,
  };
}

function splitChapter(): MapModule {
  return chapter({
    knowledge_points: [point("kp1", "Separable features", "mastered"), point("kp2", "Kernel trick")],
    sections: [
      {
        id: "s1",
        name: "Foundations",
        order: 0,
        knowledge_points: [point("kp1", "Separable features", "mastered"), point("kp2", "Kernel trick")],
      },
      {
        id: "s2",
        name: "Applications",
        order: 1,
        knowledge_points: [point("kp3", "Support vectors", "learning")],
      },
    ],
  });
}

function topic(modules: MapModule[]): MasteryTopic {
  const all = modules.flatMap((module) =>
    module.sections?.length
      ? module.sections.flatMap((section) => section.knowledge_points)
      : module.knowledge_points,
  );
  const mastered = all.filter((entry) => entry.status === "mastered").length;
  return {
    path_id: "path-1",
    name: "Kernels",
    metadata: {
      path_id: "path-1",
      goal: "Learn kernels",
      description: "",
      emoji: "",
      map_seed: 1,
      status: "active",
      created_at: 1,
      updated_at: 1,
    },
    sources: [],
    path_revision: 1,
    next: {
      action: "teach",
      knowledge_point_id: "kp2",
      knowledge_point_name: "Kernel trick",
      knowledge_point_type: "concept",
      status: "new",
      gate: "qualitative",
      mastery: 0,
      threshold: 1,
      reason: "",
      forgetting_risk: 0,
      pending_prompt: "",
      session_id: "",
    },
    map: {
      name: "Kernels",
      counts: { mastered, learning: 0, new: all.length - mastered, total: all.length },
      due_reviews: 0,
      complete: false,
      modules,
    },
    reviews: [],
    learner_profile: null,
    session_count: 0,
    updated_at: 1,
  };
}

describe("mastery outline rendering", () => {
  it("shows chapter → section → individual knowledge points, with summed progress", () => {
    render(
      <ModuleOutline
        topic={topic([splitChapter()])}
        revision={1}
        selectedId={null}
        zh={false}
        onSelect={() => {}}
        onOverride={async () => {}}
      />,
    );

    expect(screen.getByText("Chapter 1")).toBeTruthy();
    expect(screen.getByText("Foundations")).toBeTruthy();
    expect(screen.getByText("Applications")).toBeTruthy();
    // Each point is its own row: the split is visible, not collapsed into one.
    expect(screen.getByText("Separable features")).toBeTruthy();
    expect(screen.getByText("Kernel trick")).toBeTruthy();
    expect(screen.getByText("Support vectors")).toBeTruthy();
    // Chapter sums its sections; sections sum their points.
    expect(screen.getByText("1/3")).toBeTruthy();
    expect(screen.getByText("1/2")).toBeTruthy();
    expect(screen.getByText("0/1")).toBeTruthy();
    // The old name for a chapter is gone from this surface.
    expect(screen.queryByText(/Module \d/)).toBeNull();
  });

  it("wraps a legacy chapter in an unnamed implicit section", () => {
    const legacy = chapter({
      knowledge_points: [point("kp1", "Old coarse point", "mastered"), point("kp2", "Another")],
    });
    render(
      <ModuleOutline
        topic={topic([legacy])}
        revision={1}
        selectedId={null}
        zh={false}
        onSelect={() => {}}
        onOverride={async () => {}}
      />,
    );

    expect(screen.getByText("Old coarse point")).toBeTruthy();
    expect(screen.getByText("Another")).toBeTruthy();
    expect(screen.getByText("1/2")).toBeTruthy();
    // No section heading is invented for data that has no sections.
    expect(screen.queryByText("Untitled section")).toBeNull();
  });

  it("collapses a long chapter to its heading", () => {
    render(
      <ModuleOutline
        topic={topic([splitChapter()])}
        revision={1}
        selectedId={null}
        zh={false}
        onSelect={() => {}}
        onOverride={async () => {}}
      />,
    );

    fireEvent.click(screen.getByLabelText("Collapse chapter"));

    expect(screen.queryByText("Foundations")).toBeNull();
    expect(screen.queryByText("Kernel trick")).toBeNull();
    expect(screen.getByText("Chapter 1")).toBeTruthy();
  });

  it("renders the study rail with section headings and one dot per point", () => {
    render(
      <StudyOutline
        topic={topic([splitChapter()])}
        currentPointId="kp2"
        collapsed={false}
        onToggleCollapsed={() => {}}
      />,
    );

    expect(screen.getByText("Foundations")).toBeTruthy();
    expect(screen.getByText("Applications")).toBeTruthy();
    expect(screen.getByText("Separable features")).toBeTruthy();
    expect(screen.getByText("Kernel trick")).toBeTruthy();
    expect(screen.getByText("1/3")).toBeTruthy();
  });
});

describe("learning board rendering", () => {
  function boardModule(): BoardModule {
    return {
      id: "c1",
      name: "Chapter one",
      order: 0,
      mastered: 1,
      total: 3,
      cards: [
        {
          id: "kp1",
          name: "Separable features",
          type: "concept",
          module_id: "c1",
          module_name: "Chapter one",
          section_id: "s1",
          section_name: "Foundations",
          status: "mastered",
          mastery_level: 1,
          next_review_at: null,
          position: { column: 0, row: 0 },
        },
        {
          id: "kp2",
          name: "Kernel trick",
          type: "concept",
          module_id: "c1",
          module_name: "Chapter one",
          section_id: "s1",
          section_name: "Foundations",
          status: "new",
          mastery_level: 0,
          next_review_at: null,
          position: { column: 0, row: 1 },
        },
        {
          id: "kp3",
          name: "Support vectors",
          type: "procedure",
          module_id: "c1",
          module_name: "Chapter one",
          section_id: "s2",
          section_name: "Applications",
          status: "learning",
          mastery_level: 0.4,
          next_review_at: null,
          position: { column: 0, row: 2 },
        },
      ],
      sections: [
        { id: "s1", name: "Foundations", order: 0 },
        { id: "s2", name: "Applications", order: 1 },
      ],
    };
  }

  it("groups cards under their sections while keeping each card its own entry", () => {
    render(
      <LearningBoard
        pathId="path-1"
        modules={[boardModule()]}
        revision={1}
        zh={false}
        onStartTutoring={() => {}}
      />,
    );

    expect(screen.getByText("Foundations")).toBeTruthy();
    expect(screen.getByText("Applications")).toBeTruthy();
    expect(screen.getByText("Separable features")).toBeTruthy();
    expect(screen.getByText("Kernel trick")).toBeTruthy();
    expect(screen.getByText("Support vectors")).toBeTruthy();
    expect(screen.getByText("1/3")).toBeTruthy();
    expect(screen.getByText("1/2")).toBeTruthy();
    expect(screen.getByText("0/1")).toBeTruthy();
  });
});
