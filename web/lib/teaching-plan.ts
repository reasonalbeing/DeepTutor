/**
 * Readers for the teaching plan. [local patch: P-055]
 *
 * The plan is advisory: what each objective covers, how far to take it, and
 * what "learned" means. It is *not* an assessment — mastery still comes from
 * the engine — so every reader here treats a missing plan, a missing entry and
 * a half-filled entry as ordinary states, never as an error.
 *
 * The payload is deliberately loose (see ``TeachingPlanView``): the server
 * omits blank fields rather than sending empty ones, and keys of `modules` /
 * `points` may point at ids the reader cannot resolve (a draft being confirmed
 * still carries draft ids). Both resolve to "nothing to show".
 */

import type {
  TeachingPlanCourse,
  TeachingPlanModule,
  TeachingPlanPayload,
  TeachingPlanPoint,
  TeachingPlanView,
} from "@/lib/learning-api";

import type { Translate } from "@/components/space/learning/format";

/**
 * Bloom's revised six → label key. `recognize` is the floor of a mastery
 * objective, `create` the open ceiling. "Explain" / "Apply" / "Create" already
 * exist as catalog keys and mean the same thing here, so the badge reuses them
 * rather than shipping a second, near-identical set of labels.
 */
const DEPTH_LABEL_KEYS: Record<string, string> = {
  recognize: "Recognize",
  explain: "Explain",
  apply: "Apply",
  analyze: "Analyze",
  evaluate: "Evaluate",
  create: "Create",
};

/** Human label for a depth, or the raw value when it is outside the six. */
export function teachingDepthLabel(depth: string, t: Translate): string {
  const key = DEPTH_LABEL_KEYS[depth];
  if (!key) return depth;
  return t(key);
}

function entryOf<T extends object>(
  bucket: Record<string, T> | undefined,
  id: string,
): T | null {
  if (!bucket || !id) return null;
  const entry = bucket[id];
  return entry && typeof entry === "object" ? entry : null;
}

/** This objective's plan entry, or null when it has none. */
export function teachingPlanPoint(
  plan: TeachingPlanView | null | undefined,
  pointId: string,
): TeachingPlanPoint | null {
  return entryOf(plan?.points, pointId);
}

/** This chapter's plan entry, or null when it has none. */
export function teachingPlanModule(
  plan: TeachingPlanView | null | undefined,
  moduleId: string,
): TeachingPlanModule | null {
  return entryOf(plan?.modules, moduleId);
}

/** Whether a point entry says anything worth rendering. */
export function hasPointPlan(
  entry: TeachingPlanPoint | null,
): entry is TeachingPlanPoint {
  if (!entry) return false;
  return Boolean(
    entry.summary?.trim() ||
      entry.depth ||
      entry.mastery_criteria?.trim() ||
      entry.note?.trim() ||
      entry.minutes,
  );
}

/** The course-level fields that have content, in display order. */
export function hasCoursePlan(
  course: TeachingPlanCourse | undefined,
): course is TeachingPlanCourse {
  if (!course) return false;
  return Boolean(
    course.overview?.trim() ||
      course.strategy?.trim() ||
      (Array.isArray(course.assessment) && course.assessment.length > 0) ||
      course.completion?.trim(),
  );
}

/**
 * The course fields of a plan, whichever shape it arrived in.
 *
 * A saved topic nests them under `course`; a draft sends its plan as the
 * model's own dump, with the same four fields at the top level. Reading both
 * keeps the preview a confirm step renders identical to the card the course
 * page shows afterwards.
 */
export function teachingPlanCourse(
  plan: TeachingPlanView | TeachingPlanPayload | null | undefined,
): TeachingPlanCourse | undefined {
  if (!plan) return undefined;
  if (plan.course) return plan.course;
  const flat = plan as Partial<TeachingPlanCourse>;
  if (!flat.overview && !flat.strategy && !flat.assessment && !flat.completion) {
    return undefined;
  }
  return {
    overview: flat.overview,
    strategy: flat.strategy,
    assessment: flat.assessment,
    completion: flat.completion,
  };
}

/** A chapter's strategy and time budget, trimmed; either half may be empty. */
export function teachingPlanModuleSummary(
  plan: TeachingPlanView | null | undefined,
  moduleId: string,
): { strategy: string; minutes: number } {
  const entry = teachingPlanModule(plan, moduleId);
  return {
    strategy: entry?.strategy?.trim() ?? "",
    minutes: entry?.minutes && entry.minutes > 0 ? entry.minutes : 0,
  };
}
