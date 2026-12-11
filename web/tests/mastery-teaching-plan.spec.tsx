import { fireEvent, render, screen } from "@testing-library/react";
import { useState } from "react";
import { describe, expect, it, vi } from "vitest";

import { CoursePlanCard } from "@/components/space/learning/CoursePlanCard";
import { ModuleOutline } from "@/components/space/learning/ModuleOutline";
import { StudyOutline } from "@/components/space/learning/StudyOutline";
import { initI18n } from "@/i18n/init";
import type {
  MapKnowledgePoint,
  MapModule,
  MasteryTopic,
  TeachingPlanView,
} from "@/lib/learning-api";

// The drawer asks the engine for evidence as soon as it opens. These cases are
// about the plan, which arrives with the topic, so the report is left pending
// forever: the plan block must be readable before — and without — that call.
vi.mock("@/lib/learning-api", async (importOriginal) => {
  const actual = await importOriginal<typeof import("@/lib/learning-api")>();
  return { ...actual, fetchObjectiveReport: () => new Promise(() => {}) };
});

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
    knowledge_points: [point("kp1", "Kernel trick"), point("kp2", "Support vectors")],
    ...overrides,
  };
}

function plan(overrides: Partial<TeachingPlanView> = {}): TeachingPlanView {
  return {
    mode: "dashboard",
    course: {
      overview: "A short course on kernels.",
      strategy: "Start from intuition, then the algebra.",
      assessment: ["Explain the kernel trick in your own words."],
      completion: "Solve three kernel problems unaided.",
    },
    modules: {
      c1: { strategy: "Build the intuition first", minutes: 120 },
    },
    points: {
      kp1: {
        summary: "Why the kernel trick avoids an explicit feature map.",
        depth: "apply",
        mastery_criteria: "Apply it to a non-linear boundary.",
        note: "Contrast with the explicit mapping.",
        minutes: 20,
      },
      kp2: {
        summary: "Maximum margin, without any plan detail.",
      },
    },
    updated_at: 1765,
    ...overrides,
  };
}

function topic(
  modules: MapModule[],
  teachingPlan: TeachingPlanView | null = null,
): MasteryTopic {
  const all = modules.flatMap((module) => module.knowledge_points);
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
      knowledge_point_id: "kp1",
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
      counts: { mastered: 0, learning: 0, new: all.length, total: all.length },
      due_reviews: 0,
      complete: false,
      modules,
    },
    reviews: [],
    learner_profile: null,
    teaching_plan: teachingPlan,
    session_count: 0,
    updated_at: 1,
  };
}

function outline(subject: MasteryTopic) {
  function Harness() {
    // Selection lives in the page, so the outline is controlled: a stateful
    // stand-in is what actually opens a row's drawer.
    const [selected, setSelected] = useState<string | null>(null);
    return (
      <ModuleOutline
        topic={subject}
        revision={1}
        selectedId={selected}
        zh={false}
        onSelect={setSelected}
        onOverride={async () => {}}
      />
    );
  }
  return render(<Harness />);
}

describe("teaching plan in the outline", () => {
  it("shows a chapter's strategy beside its heading", () => {
    outline(topic([chapter()], plan()));

    expect(screen.getByText("Build the intuition first · 120 min")).toBeTruthy();
  });

  it("renders a point's plan when its row is expanded", () => {
    outline(topic([chapter()], plan()));

    expect(screen.queryByText("This lesson")).toBeNull();
    fireEvent.click(screen.getByText("Kernel trick"));

    expect(screen.getByText("This lesson")).toBeTruthy();
    expect(screen.getByText("Apply")).toBeTruthy();
    expect(
      screen.getByText("Why the kernel trick avoids an explicit feature map."),
    ).toBeTruthy();
    expect(screen.getByText("Mastery criteria")).toBeTruthy();
    expect(screen.getByText("Apply it to a non-linear boundary.")).toBeTruthy();
    expect(screen.getByText("Teaching note")).toBeTruthy();
    expect(screen.getByText("20 min")).toBeTruthy();
  });

  it("keeps a partially planned point quiet about what it lacks", () => {
    outline(topic([chapter()], plan()));

    fireEvent.click(screen.getByText("Support vectors"));

    expect(
      screen.getByText("Maximum margin, without any plan detail."),
    ).toBeTruthy();
    expect(screen.queryByText("Mastery criteria")).toBeNull();
    expect(screen.queryByText("Teaching note")).toBeNull();
  });

  it("renders no plan block for a point that has no entry", () => {
    outline(
      topic(
        [chapter({ knowledge_points: [point("kp1", "Kernel trick")] })],
        plan({ points: {} }),
      ),
    );
    fireEvent.click(screen.getByText("Kernel trick"));

    expect(screen.queryByText("This lesson")).toBeNull();
  });

  it("keeps a path without a plan exactly as it was", () => {
    outline(topic([chapter()], null));

    expect(screen.queryByText("Build the intuition first · 120 min")).toBeNull();
    fireEvent.click(screen.getByText("Kernel trick"));
    expect(screen.queryByText("This lesson")).toBeNull();
  });
});

describe("teaching plan in the study rail", () => {
  it("shows the current point's summary and no other point's", () => {
    render(
      <StudyOutline
        topic={topic([chapter()], plan())}
        currentPointId="kp1"
        collapsed={false}
        onToggleCollapsed={() => {}}
      />,
    );

    expect(
      screen.getByText("Why the kernel trick avoids an explicit feature map."),
    ).toBeTruthy();
    expect(
      screen.queryByText("Maximum margin, without any plan detail."),
    ).toBeNull();
  });

  it("adds no summary line when the topic has no plan", () => {
    const { container } = render(
      <StudyOutline
        topic={topic([chapter()], null)}
        currentPointId="kp1"
        collapsed={false}
        onToggleCollapsed={() => {}}
      />,
    );

    expect(container.textContent).not.toContain(
      "Why the kernel trick avoids an explicit feature map.",
    );
  });
});

describe("course plan card", () => {
  it("names the four course-level fields", () => {
    render(<CoursePlanCard plan={plan()} />);

    expect(screen.getByText("Course plan")).toBeTruthy();
    expect(screen.getByText("Course overview")).toBeTruthy();
    // The overview is both the collapsed preview and the first row of the body.
    expect(screen.getAllByText("A short course on kernels.").length).toBeGreaterThan(0);
    expect(screen.getByText("Start from intuition, then the algebra.")).toBeTruthy();
    expect(
      screen.getByText("Explain the kernel trick in your own words."),
    ).toBeTruthy();
    expect(screen.getByText("Solve three kernel problems unaided.")).toBeTruthy();
  });

  it("renders nothing when there is no course-level plan to show", () => {
    const { container: withoutPlan } = render(<CoursePlanCard plan={null} />);
    expect(withoutPlan.firstChild).toBeNull();

    const { container: withoutCourse } = render(
      <CoursePlanCard plan={plan({ course: {} })} />,
    );
    expect(withoutCourse.firstChild).toBeNull();
  });

  it("reads a draft's flat plan, which keeps the course fields at the top", () => {
    // `POST /topics/draft` returns TeachingPlan's own dump: no `course` wrapper.
    render(
      <CoursePlanCard
        plan={{ overview: "Flat overview.", strategy: "Flat strategy." }}
      />,
    );

    expect(screen.getByText("Course overview")).toBeTruthy();
    expect(screen.getByText("Flat strategy.")).toBeTruthy();
  });
});
