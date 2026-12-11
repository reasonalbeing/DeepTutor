import type {
  BoardCard,
  BoardModule,
  MapKnowledgePoint,
  MapModule,
  MasteryMap,
  ObjectiveStatus,
} from "@/lib/learning-api";

/**
 * The outline as the learner reads it: chapter → section → knowledge point.
 *
 * A chapter is what the backend still calls a module. A section groups the
 * points inside a chapter and owns no mastery state of its own: both chapters
 * and sections show `mastered/total` summed over the points beneath them, and
 * nothing gates on them. The knowledge point stays the only unit that is
 * taught, graded and reviewed.
 *
 * Old outlines predate sections. They are not migrated in the browser — the
 * points they carry are placed in one implicit section that keeps their order
 * and status, so a chapter whose API response has no `sections` renders and
 * behaves exactly as before.
 */

/** One section of a chapter, with its progress summed from its points. */
export interface OutlineSection {
  id: string;
  name: string;
  order: number;
  /**
   * Synthesized for a chapter that came without sections. Readers suppress
   * its heading; writers may promote it when the learner splits the chapter.
   */
  implicit: boolean;
  knowledge_points: MapKnowledgePoint[];
  mastered: number;
  total: number;
}

/** One chapter (backend `module`), with its sections and summed progress. */
export interface OutlineChapter {
  id: string;
  name: string;
  /** What the chapter is for, in one sentence; may be empty on old outlines. */
  objective: string;
  order: number;
  sections: OutlineSection[];
  mastered: number;
  total: number;
}

/** Where a knowledge point sits in the outline. */
export interface OutlineLocation {
  chapter: OutlineChapter;
  section: OutlineSection;
  point: MapKnowledgePoint;
}

/**
 * A section as it may arrive from a backend that has not finished the rename:
 * `points` and `title` are accepted alongside `knowledge_points` and `name`.
 */
type RawSection = {
  id?: unknown;
  name?: unknown;
  title?: unknown;
  order?: unknown;
  knowledge_points?: unknown;
  points?: unknown;
};

function text(value: unknown): string {
  return typeof value === "string" ? value.trim() : "";
}

function numberOf(value: unknown, fallback: number): number {
  return typeof value === "number" && Number.isFinite(value) ? value : fallback;
}

function pointsOf(value: unknown): MapKnowledgePoint[] {
  if (!Array.isArray(value)) return [];
  return value.filter(
    (point): point is MapKnowledgePoint =>
      Boolean(point) && typeof point === "object" && "id" in point,
  );
}

function countPoints(points: readonly { status?: ObjectiveStatus }[]) {
  let mastered = 0;
  for (const point of points) {
    if (point.status === "mastered") mastered += 1;
  }
  return { mastered, total: points.length };
}

/** Progress summed from the points themselves — never a stored chapter total. */
export function outlineProgress(
  points: readonly { status?: ObjectiveStatus }[],
): { mastered: number; total: number } {
  return countPoints(points);
}

function implicitSectionId(chapterId: string): string {
  return `${chapterId}::implicit-section`;
}

function orderedSections(module: MapModule): OutlineSection[] {
  const raw = Array.isArray(module.sections)
    ? (module.sections as unknown as RawSection[])
    : [];

  const sections: OutlineSection[] = [];
  const seen = new Set<string>();
  raw.forEach((section, index) => {
    const points = pointsOf(section.knowledge_points ?? section.points);
    const id =
      text(section.id) || `${module.id}::section-${index}`;
    const name = text(section.name) || text(section.title) || text(module.name);
    sections.push({
      id,
      name,
      order: numberOf(section.order, index),
      implicit: false,
      knowledge_points: points.filter((point) => {
        if (seen.has(point.id)) return false;
        seen.add(point.id);
        return true;
      }),
      ...countPoints(points),
    });
  });

  // A sectioned response may still carry points at the chapter level (an
  // older writer, or a point added between section writes). Fold those into a
  // trailing section rather than dropping them.
  const strays = module.knowledge_points.filter((point) => !seen.has(point.id));
  if (strays.length > 0) {
    sections.push({
      id: `${module.id}::loose-section`,
      name: text(module.name),
      order: sections.length,
      implicit: sections.length === 0,
      knowledge_points: strays,
      ...countPoints(strays),
    });
  }

  if (sections.length === 0) {
    // Legacy chapter: one implicit section holding every point, in order.
    const points = module.knowledge_points;
    sections.push({
      id: implicitSectionId(module.id),
      name: text(module.name),
      order: 0,
      implicit: true,
      knowledge_points: points,
      ...countPoints(points),
    });
  }

  return sections
    .slice()
    .sort((left, right) => left.order - right.order)
    .map((section, index) => ({ ...section, order: index }));
}

/** The chapter's sections, with a legacy chapter wrapped in one implicit one. */
export function chapterSections(module: MapModule): OutlineSection[] {
  return orderedSections(module);
}

/** The whole map as chapters → sections → points, progress summed bottom-up. */
export function outlineChapters(
  map: Pick<MasteryMap, "modules">,
): OutlineChapter[] {
  return map.modules
    .map((module) => {
      const sections = orderedSections(module);
      const points = sections.flatMap((section) => section.knowledge_points);
      return {
        id: module.id,
        name: module.name,
        objective: module.objective,
        order: module.order,
        sections,
        ...countPoints(points),
      } satisfies OutlineChapter;
    })
    .sort((left, right) => left.order - right.order);
}

/** Every point in reading order, with its chapter and section. */
export function outlineLocations(
  chapters: readonly OutlineChapter[],
): OutlineLocation[] {
  const locations: OutlineLocation[] = [];
  for (const chapter of chapters) {
    for (const section of chapter.sections) {
      for (const point of section.knowledge_points) {
        locations.push({ chapter, section, point });
      }
    }
  }
  return locations;
}

/** Where one point sits, or null when the outline no longer holds it. */
export function outlineLocationOf(
  chapters: readonly OutlineChapter[],
  pointId: string,
): OutlineLocation | null {
  for (const chapter of chapters) {
    for (const section of chapter.sections) {
      const point = section.knowledge_points.find((entry) => entry.id === pointId);
      if (point) return { chapter, section, point };
    }
  }
  return null;
}

/** The first point the tutor has not mastered yet — the reader's next stop. */
export function firstUnmasteredPoint(
  chapters: readonly OutlineChapter[],
): MapKnowledgePoint | null {
  for (const chapter of chapters) {
    for (const section of chapter.sections) {
      for (const point of section.knowledge_points) {
        if (point.status !== "mastered") return point;
      }
    }
  }
  return null;
}

/** A section on the learning board, grouped from its cards. */
export interface BoardSection {
  id: string;
  name: string;
  order: number;
  implicit: boolean;
  cards: BoardCard[];
  mastered: number;
  total: number;
}

const BOARD_SECTION_SEPARATOR = "\u0000";

/**
 * The board's cards grouped by section. A board that has not been split yet
 * (every card without a `section_id`) yields one implicit section, so the
 * column keeps its flat, pre-section order.
 */
export function boardSections(module: BoardModule): BoardSection[] {
  const groups = new Map<
    string,
    { name: string; order: number; cards: BoardCard[] }
  >();
  const declared = Array.isArray(module.sections) ? module.sections : [];

  const orderOfSection = (id: string): number | null => {
    const declaredSection = declared.find((section) => section.id === id);
    return declaredSection ? declaredSection.order : null;
  };

  module.cards.forEach((card, index) => {
    const id = text(card.section_id);
    const key = id || `${module.id}::implicit-section`;
    const existing = groups.get(key);
    const name = text(card.section_name) || (id ? id : text(module.name));
    if (existing) {
      existing.cards.push(card);
      return;
    }
    groups.set(key, {
      name,
      order: id ? orderOfSection(id) ?? groups.size : index,
      cards: [card],
    });
  });

  const sections: BoardSection[] = [...groups.entries()].map(
    ([id, group], index) => ({
      id,
      name: group.name,
      order: Number.isFinite(group.order) ? group.order : index,
      implicit: !text(id) || id.endsWith("::implicit-section"),
      cards: group.cards,
      ...countPoints(
        group.cards.map((card) => ({ status: card.status })),
      ),
    }),
  );

  if (sections.length === 0) {
    sections.push({
      id: `${module.id}::implicit-section`,
      name: text(module.name),
      order: 0,
      implicit: true,
      cards: [],
      mastered: 0,
      total: 0,
    });
  }

  return sections
    .sort((left, right) => left.order - right.order)
    .map((section, index) => ({ ...section, order: index }));
}

/** Stable key for a board section column, used only by readers. */
export function boardSectionKey(moduleId: string, section: BoardSection): string {
  return `${moduleId}${BOARD_SECTION_SEPARATOR}${section.id}`;
}
