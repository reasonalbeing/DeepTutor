import type {
  ModuleInit,
  ModuleInitPoint,
  ModuleInitSection,
  TopicDraft,
} from "@/lib/learning-api";

export type RouteDraftIssue =
  | { code: "no_regions" }
  | { code: "blank_region"; moduleIndex: number }
  | { code: "no_waypoints"; moduleIndex: number }
  | {
      code: "blank_section";
      moduleIndex: number;
      sectionIndex: number;
    }
  | {
      code: "no_section_points";
      moduleIndex: number;
      sectionIndex: number;
    }
  | {
      code: "blank_waypoint";
      moduleIndex: number;
      sectionIndex: number;
      waypointIndex: number;
    };

function move<T>(items: T[], from: number, to: number): T[] {
  if (
    from === to ||
    from < 0 ||
    to < 0 ||
    from >= items.length ||
    to >= items.length
  ) {
    return items;
  }
  const next = [...items];
  const [item] = next.splice(from, 1);
  next.splice(to, 0, item);
  return next;
}

function sectionIdFor(moduleId: string, index: number): string {
  return `${moduleId}::draft-section-${index}`;
}

function implicitSectionId(moduleId: string): string {
  return `${moduleId}::implicit-section`;
}

/** A chapter's points, in reading order, mirrored from its sections. */
export function chapterPointsOf(module: ModuleInit): ModuleInitPoint[] {
  if (!module.sections || module.sections.length === 0) {
    return module.knowledge_points ?? [];
  }
  return module.sections.flatMap((section) => section.knowledge_points);
}

/**
 * Ensure the canonical editor shape: every chapter has at least one section,
 * `knowledge_points` mirrors the section order, and positional fields agree.
 * A chapter that arrived without sections is wrapped in one implicit section,
 * which serializes back to the older flat payload until the learner splits it.
 */
export function normalizeRouteModules(modules: ModuleInit[]): ModuleInit[] {
  return modules.map((module, order) => {
    const existingSections =
      Array.isArray(module.sections) && module.sections.length > 0
        ? module.sections
        : [
            {
              id: implicitSectionId(module.id),
              name: module.name,
              order: 0,
              implicit: true,
              knowledge_points: module.knowledge_points ?? [],
            } satisfies ModuleInitSection,
          ];

    const sections = existingSections.map((section, sectionIndex) => ({
      ...section,
      id: section.id || sectionIdFor(module.id, sectionIndex),
      order: sectionIndex,
      knowledge_points: section.knowledge_points.map((point) => ({
        ...point,
        module_id: module.id,
      })),
    }));

    return {
      ...module,
      order,
      sections,
      knowledge_points: sections.flatMap((section) => section.knowledge_points),
    };
  });
}

/** The chapters as the API knows them before the editor's sections are added. */
export function normalizeRouteDraft(draft: TopicDraft): TopicDraft {
  return { ...draft, modules: normalizeRouteModules(draft.modules) };
}

/**
 * What to send. A chapter still wrapped in its single implicit section is sent
 * flat, exactly as before, so an outline the learner never split keeps the
 * payload the current backend accepts. Only a chapter that was actually split
 * — or promoted by editing a section — sends `sections`.
 */
export function routeModulesPayload(modules: ModuleInit[]): ModuleInit[] {
  return normalizeRouteModules(modules).map((module) => {
    const sections = module.sections ?? [];
    const explicit =
      sections.length > 1 || sections.some((section) => !section.implicit);
    if (!explicit) {
      return {
        ...module,
        sections: undefined,
        knowledge_points: chapterPointsOf(module),
      };
    }
    return {
      ...module,
      sections: sections.map((section) => ({
        ...section,
        implicit: false,
        knowledge_points: section.knowledge_points,
      })),
      // Sections are authoritative on write; the flat mirror is omitted so a
      // section-aware backend cannot create the same point twice.
      knowledge_points: undefined,
    };
  });
}

export function moveRouteModule(
  draft: TopicDraft,
  from: number,
  to: number,
): TopicDraft {
  return {
    ...draft,
    modules: normalizeRouteModules(move(draft.modules, from, to)),
  };
}

/** Reorder sections inside one chapter, carrying their points with them. */
export function moveRouteSection(
  draft: TopicDraft,
  moduleIndex: number,
  from: number,
  to: number,
): TopicDraft {
  const modules = normalizeRouteModules(draft.modules);
  const chapter = modules[moduleIndex];
  if (!chapter) return draft;
  modules[moduleIndex] = {
    ...chapter,
    sections: move(chapter.sections ?? [], from, to),
  };
  return { ...draft, modules: normalizeRouteModules(modules) };
}

/** Reorder a point inside one section. */
export function moveRouteSectionWaypoint(
  draft: TopicDraft,
  moduleIndex: number,
  sectionIndex: number,
  from: number,
  to: number,
): TopicDraft {
  const modules = normalizeRouteModules(draft.modules);
  const chapter = modules[moduleIndex];
  const section = chapter?.sections?.[sectionIndex];
  if (!chapter || !section) return draft;
  const sections = [...(chapter.sections ?? [])];
  sections[sectionIndex] = {
    ...section,
    knowledge_points: move(section.knowledge_points, from, to),
  };
  modules[moduleIndex] = { ...chapter, sections };
  return { ...draft, modules: normalizeRouteModules(modules) };
}

/**
 * Reorder a point across the whole chapter. Kept for the flat outline, where
 * the moving row and the rows around it belong to the same section.
 */
export function moveRouteWaypoint(
  draft: TopicDraft,
  moduleIndex: number,
  from: number,
  to: number,
): TopicDraft {
  const modules = normalizeRouteModules(draft.modules);
  const chapter = modules[moduleIndex];
  if (!chapter) return draft;
  const flat = chapterPointsOf(chapter);
  const reordered = move(flat, from, to);
  // Rebuild the chapter's sections so the moved point stays in its section but
  // the section order follows the new flat order.
  const sections = (chapter.sections ?? []).map((section) => ({
    ...section,
    knowledge_points: reordered.filter((point) =>
      section.knowledge_points.some((entry) => entry.id === point.id),
    ),
  }));
  modules[moduleIndex] = { ...chapter, sections };
  return { ...draft, modules: normalizeRouteModules(modules) };
}

/** Split a chapter: append an empty section and give the implicit one a name. */
export function addRouteSection(
  draft: TopicDraft,
  moduleIndex: number,
): TopicDraft {
  const modules = normalizeRouteModules(draft.modules);
  const chapter = modules[moduleIndex];
  if (!chapter) return draft;
  const sections = (chapter.sections ?? []).map((section) =>
    section.implicit
      ? {
          ...section,
          id: section.id || sectionIdFor(chapter.id, 0),
          name: section.name || chapter.name,
          implicit: false,
        }
      : section,
  );
  sections.push({
    id: sectionIdFor(chapter.id, sections.length),
    name: "",
    order: sections.length,
    implicit: false,
    knowledge_points: [],
  });
  modules[moduleIndex] = { ...chapter, sections };
  return { ...draft, modules: normalizeRouteModules(modules) };
}

/**
 * Remove a section. A chapter must keep one section; removing the last one is
 * a no-op. Points inside a removed section are dropped with it, which is the
 * same contract as removing a point.
 */
export function removeRouteSection(
  draft: TopicDraft,
  moduleIndex: number,
  sectionIndex: number,
): TopicDraft {
  const modules = normalizeRouteModules(draft.modules);
  const chapter = modules[moduleIndex];
  const sections = chapter?.sections ?? [];
  if (!chapter || sections.length <= 1) return draft;
  modules[moduleIndex] = {
    ...chapter,
    sections: sections.filter((_, index) => index !== sectionIndex),
  };
  return { ...draft, modules: normalizeRouteModules(modules) };
}

export function routeDraftIssues(draft: TopicDraft): RouteDraftIssue[] {
  if (draft.modules.length === 0) return [{ code: "no_regions" }];
  const issues: RouteDraftIssue[] = [];
  draft.modules.forEach((module, moduleIndex) => {
    if (!module.name.trim()) issues.push({ code: "blank_region", moduleIndex });
    const sections: ModuleInitSection[] = module.sections?.length
      ? module.sections
      : [
          {
            id: implicitSectionId(module.id),
            name: module.name,
            order: 0,
            implicit: true,
            knowledge_points: module.knowledge_points ?? [],
          } satisfies ModuleInitSection,
        ];
    sections.forEach((section, sectionIndex) => {
      // An implicit section is the chapter itself, so it has no name of its
      // own to validate and no "no points" rule beyond the chapter's.
      if (!section.implicit && !section.name.trim()) {
        issues.push({ code: "blank_section", moduleIndex, sectionIndex });
      }
      if (!section.implicit && section.knowledge_points.length === 0) {
        issues.push({ code: "no_section_points", moduleIndex, sectionIndex });
      }
      section.knowledge_points.forEach((point, waypointIndex) => {
        if (!point.name.trim()) {
          issues.push({
            code: "blank_waypoint",
            moduleIndex,
            sectionIndex,
            waypointIndex,
          });
        }
      });
    });
    if (chapterPointsOf(module).length === 0) {
      issues.push({ code: "no_waypoints", moduleIndex });
    }
  });
  return issues;
}

export function isRouteDraftValid(draft: TopicDraft): boolean {
  return routeDraftIssues(draft).length === 0;
}
