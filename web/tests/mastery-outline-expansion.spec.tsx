/**
 * The study rail's in-place expansion. [local patch: P-056]
 *
 * The rail used to be a read-out: a learner on a session page could see where
 * the tutor was but could not ask anything of the outline itself, so the only
 * expanding outline in the product was the one on the topic page — a click that
 * did nothing from the screen they were actually on. These cases pin the two
 * halves of the fix: the rows are controls only when the page gives them
 * something to do, and the block they open carries the plan plus the point's
 * current standing.
 */
import { fireEvent, render, screen } from "@testing-library/react";
import { useState } from "react";
import { beforeEach, afterEach, describe, expect, it, vi } from "vitest";

import { StudyOutline } from "@/components/space/learning/StudyOutline";
import { initI18n } from "@/i18n/init";
import type {
  MapKnowledgePoint,
  MapModule,
  MasteryTopic,
  ObjectiveReport,
  TeachingPlanView,
} from "@/lib/learning-api";

// The evidence request is what fills the block's last line. Answering with a
// fixed report keeps these cases about the rail rather than about the engine.
vi.mock("@/lib/learning-api", async (importOriginal) => {
  const actual = await importOriginal<typeof import("@/lib/learning-api")>();
  return {
    ...actual,
    fetchObjectiveReport: vi.fn(async () => ({
      id: "kp1",
      name: "Kernel trick",
      type: "concept",
      module_name: "Chapter one",
      status: "new",
      gate: "qualitative",
      mastered: false,
      assessed_mastered: false,
      mastery_source: "",
      override_note: "",
      mastery: 0,
      threshold: 1,
      attempts: [],
      correct_count: 0,
      explanation: "",
      review: null,
      errors: [],
    }) satisfies ObjectiveReport),
  };
});

initI18n("en");

// jsdom has no layout, so the rail's own scroll call is a no-op there. Giving
// it a spy is how "the block was brought into view" becomes observable.
let scrollIntoView: (options?: ScrollIntoViewOptions) => void;

beforeEach(() => {
  scrollIntoView = vi.fn();
  (Element.prototype as unknown as { scrollIntoView: () => void }).scrollIntoView =
    scrollIntoView;
});

afterEach(() => {
  delete (Element.prototype as unknown as { scrollIntoView?: () => void })
    .scrollIntoView;
});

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

function chapter(): MapModule {
  return {
    id: "c1",
    name: "Chapter one",
    objective: "What this chapter delivers.",
    order: 0,
    mastered: 0,
    total: 0,
    knowledge_points: [point("kp1", "Kernel trick"), point("kp2", "Support vectors")],
  };
}

function plan(): TeachingPlanView {
  return {
    mode: "dashboard",
    points: {
      kp1: {
        summary: "Why the kernel trick avoids an explicit feature map.",
        depth: "apply",
        mastery_criteria: "Apply it to a non-linear boundary.",
      },
    },
    updated_at: 1765,
  };
}

function topic(teachingPlan: TeachingPlanView | null = null): MasteryTopic {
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
      knowledge_point_name: "Support vectors",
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
      counts: { mastered: 0, learning: 0, new: 2, total: 2 },
      due_reviews: 0,
      complete: false,
      modules: [chapter()],
    },
    reviews: [],
    learner_profile: null,
    teaching_plan: teachingPlan,
    session_count: 0,
    updated_at: 1,
  };
}

/**
 * The row wrapper around a point's name — the element whose class string says
 * whether the rail is a control or a read-out.
 */
function rowOf(name: string): HTMLElement {
  return screen.getByText(name).parentElement!.parentElement!;
}

/** The rail as the session page drives it: selection lives one level up. */
function Rail({
  subject,
  onSelectPoint,
}: {
  subject: MasteryTopic;
  onSelectPoint?: (id: string | null) => void;
}) {
  const [selected, setSelected] = useState<string | null>(null);
  return (
    <StudyOutline
      topic={subject}
      currentPointId="kp2"
      collapsed={false}
      onToggleCollapsed={() => {}}
      selectedPointId={selected}
      onSelectPoint={(id) => {
        onSelectPoint?.(id);
        setSelected(id);
      }}
    />
  );
}

describe("study rail expansion", () => {
  it("makes a knowledge point a button that reports which one was chosen", async () => {
    const onSelectPoint = vi.fn();
    render(<Rail subject={topic(plan())} onSelectPoint={onSelectPoint} />);

    const row = screen.getByRole("button", { name: /Kernel trick/ });
    expect(row.getAttribute("aria-pressed")).toBe("false");

    fireEvent.click(row);

    expect(onSelectPoint).toHaveBeenCalledWith("kp1");
    // Selection is the page's, so the control reports it back.
    expect(
      screen.getByRole("button", { name: /Kernel trick/ }).getAttribute("aria-pressed"),
    ).toBe("true");
    // …and the block it opened carries the plan plus the point's standing.
    expect(screen.getByText("This lesson")).toBeTruthy();
    expect(screen.getByText("Apply")).toBeTruthy();
    expect(
      screen.getByText("Why the kernel trick avoids an explicit feature map."),
    ).toBeTruthy();
    expect(screen.getByText("Mastery criteria")).toBeTruthy();
    expect(screen.getByText("Apply it to a non-linear boundary.")).toBeTruthy();
    expect(await screen.findByText(/状态：未掌握/)).toBeTruthy();
    expect(screen.getByText(/尝试 0 次/)).toBeTruthy();
    expect(screen.getByText(/门槛 1/)).toBeTruthy();
  });

  it("closes the block on a second click, by reporting the cleared selection", async () => {
    const onSelectPoint = vi.fn();
    render(<Rail subject={topic(plan())} onSelectPoint={onSelectPoint} />);

    fireEvent.click(screen.getByRole("button", { name: /Kernel trick/ }));
    await screen.findByText("This lesson");

    fireEvent.click(screen.getByRole("button", { name: /Kernel trick/ }));

    expect(onSelectPoint.mock.calls).toEqual([["kp1"], [null]]);
    expect(screen.queryByText("This lesson")).toBeNull();
  });

  it("brings the opened block into view without moving the rail further than it must", async () => {
    render(<Rail subject={topic(plan())} />);

    fireEvent.click(screen.getByRole("button", { name: /Kernel trick/ }));
    await screen.findByText(/状态：未掌握/);

    expect(scrollIntoView).toHaveBeenCalledWith({ block: "nearest" });
  });

  it("stays a read-out when the page gives it nothing to do", () => {
    // No handler: this is the rail as every other caller still sees it, down
    // to the class string on the row — the same template it always built.
    const { container } = render(
      <StudyOutline
        topic={topic(plan())}
        currentPointId="kp2"
        collapsed={false}
        onToggleCollapsed={() => {}}
      />,
    );

    expect(screen.queryByRole("button", { name: /Kernel trick/ })).toBeNull();
    expect(screen.getByText("Kernel trick")).toBeTruthy();
    expect(screen.queryByText("This lesson")).toBeNull();
    expect(container.innerHTML).not.toContain("group");
    expect(container.innerHTML).not.toContain("aria-pressed");
    // One row with a tint (the waypoint), one without: unchanged strings.
    expect(rowOf("Support vectors").className).toBe(
      "flex items-start gap-2 rounded-md py-[5px] pl-[18px] pr-2 bg-[color-mix(in_srgb,var(--primary)_7%,transparent)]",
    );
    expect(rowOf("Kernel trick").className).toBe(
      "flex items-start gap-2 rounded-md py-[5px] pl-[18px] pr-2 ",
    );
    expect(rowOf("Kernel trick").tagName).toBe("DIV");
    // Two children, not three: the dot and the name. Nothing else was added.
    expect(rowOf("Kernel trick").children.length).toBe(2);
  });

  it("says a point has no plan rather than opening an empty block", async () => {
    // P-055 made this reachable: a topic can arrive with no plan at all.
    render(<Rail subject={topic(null)} />);

    fireEvent.click(screen.getByRole("button", { name: /Kernel trick/ }));

    expect(
      await screen.findByText("该知识点尚未写教学计划"),
    ).toBeTruthy();
    expect(screen.queryByText("This lesson")).toBeNull();
    // The status line is still asked for: a missing plan is not missing evidence.
    expect(screen.getByText(/门槛 1/)).toBeTruthy();
  });
});
