"use client";

import { useEffect, useMemo, useState } from "react";
import { useTranslation } from "react-i18next";
import {
  Check,
  ChevronRight,
  Circle,
  CircleDot,
  Loader2,
  LockKeyhole,
  Sparkles,
  Undo2,
} from "lucide-react";

import {
  fetchObjectiveReport,
  type MapKnowledgePoint,
  type MasteryTopic,
  type ObjectiveReport,
  type TeachingPlanPoint,
} from "@/lib/learning-api";
import { outlineChapters } from "@/lib/mastery-outline";
import {
  hasPointPlan,
  teachingDepthLabel,
  teachingPlanModuleSummary,
  teachingPlanPoint,
} from "@/lib/teaching-plan";

import { knowledgeTypeLabel, topicDisplayName, type Translate } from "./format";
import { ObjectiveDetail } from "./ObjectiveDetail";

function statusLabel(point: MapKnowledgePoint, t: Translate) {
  if (point.mastery_source === "learner") return t("Marked as known");
  if (point.status === "mastered") return t("Mastered");
  if (point.status === "learning") return t("In progress");
  return t("Not started");
}

function StatusMark({ point }: { point: MapKnowledgePoint }) {
  // Fill -> ring -> outline. Progression stays legible without inventing a
  // success colour the product does not have, and without relying on hue
  // alone to carry the state.
  const base =
    "flex h-6 w-6 shrink-0 items-center justify-center rounded-full border";
  if (point.status === "mastered") {
    return (
      <span
        className={`${base} border-[var(--primary)] bg-[var(--primary)] text-[var(--primary-foreground)]`}
      >
        {point.mastery_source === "learner" ? (
          <Sparkles className="h-3 w-3" />
        ) : (
          <Check className="h-3.5 w-3.5" />
        )}
      </span>
    );
  }
  if (point.status === "learning") {
    return (
      <span
        className={`${base} border-[var(--primary)] bg-[var(--card)] text-[var(--primary)]`}
      >
        <CircleDot className="h-3.5 w-3.5" />
      </span>
    );
  }
  return (
    <span
      className={`${base} border-[var(--border)] bg-[var(--card)] text-[var(--muted-foreground)]`}
    >
      <Circle className="h-3 w-3" />
    </span>
  );
}

/**
 * The topic's modules and knowledge points, as an outline.
 *
 * This replaced an illustrated route map. The map filled the page's main
 * column but the only thing you could do with it was click a point — the same
 * affordance a list row gives in a fraction of the space, while showing far
 * more of the topic at once.
 */
export function ModuleOutline({
  topic,
  revision,
  selectedId,
  zh,
  onSelect,
  onOverride,
}: {
  topic: MasteryTopic;
  revision: number;
  selectedId: string | null;
  zh: boolean;
  onSelect: (id: string | null) => void;
  onOverride: (
    objectiveId: string,
    mastered: boolean,
    note: string,
  ) => Promise<void>;
}) {
  const { t } = useTranslation();
  const nextId = topic.next.knowledge_point_id;
  const topicName = topicDisplayName(topic, t);
  const chapters = useMemo(() => outlineChapters(topic.map), [topic.map]);
  const [collapsedChapters, setCollapsedChapters] = useState<ReadonlySet<string>>(
    () => new Set(),
  );
  const [collapsedSections, setCollapsedSections] = useState<ReadonlySet<string>>(
    () => new Set(),
  );

  const toggleIn = (
    setter: (next: ReadonlySet<string>) => void,
    current: ReadonlySet<string>,
    id: string,
  ) => {
    const next = new Set(current);
    if (next.has(id)) next.delete(id);
    else next.add(id);
    setter(next);
  };
  const allChapterIds = chapters.map((chapter) => chapter.id);
  const allSectionIds = chapters.flatMap((chapter) =>
    chapter.sections.map((section) => `${chapter.id}/${section.id}`),
  );
  const collapseAll = () => {
    setCollapsedChapters(new Set(allChapterIds));
    setCollapsedSections(new Set(allSectionIds));
  };
  const expandAll = () => {
    setCollapsedChapters(new Set());
    setCollapsedSections(new Set());
  };
  const collapsedEverything =
    allChapterIds.length > 0 && allChapterIds.every((id) => collapsedChapters.has(id));

  return (
    // One block per chapter. A chapter is the unit the learner reasons about —
    // it has its own objective, its own summed progress, and it is what
    // `mastery_revise` operates on. Sections are headings inside it, not
    // another layer of gates.
    <section
      id="mastery-outline-start"
      aria-label={t("Topic outline")}
    >
      {chapters.length > 1 && (
        <div className="flex justify-end px-2.5 pb-1">
          <button
            type="button"
            onClick={collapsedEverything ? expandAll : collapseAll}
            className="rounded-md px-2 py-1 text-[11px] text-[var(--muted-foreground)] hover:bg-[var(--accent)] hover:text-[var(--foreground)]"
          >
            {collapsedEverything ? t("Expand all") : t("Collapse all")}
          </button>
        </div>
      )}
      {chapters.map((chapter, chapterIndex) => {
        const chapterCollapsed = collapsedChapters.has(chapter.id);
        // [local patch: P-055] How this chapter is taught overall. Auxiliary,
        // so it rides in the heading as one truncating line rather than
        // earning a row of its own.
        const chapterPlan = teachingPlanModuleSummary(
          topic.teaching_plan,
          chapter.id,
        );
        const chapterPlanLine = [
          chapterPlan.strategy,
          chapterPlan.minutes > 0
            ? t("{{count}} min", { count: chapterPlan.minutes })
            : "",
        ]
          .filter(Boolean)
          .join(" · ");
        return (
        <div key={chapter.id} className="dt-outline-module">
          <div>
            <header>
              <div className="dt-outline-module-head flex-wrap">
                <button
                  type="button"
                  onClick={() =>
                    toggleIn(setCollapsedChapters, collapsedChapters, chapter.id)
                  }
                  aria-expanded={!chapterCollapsed}
                  aria-label={t(chapterCollapsed ? "Expand chapter" : "Collapse chapter")}
                  className="-ml-1 flex shrink-0 items-center rounded p-1 text-[var(--muted-foreground)] hover:bg-[var(--accent)] hover:text-[var(--foreground)]"
                >
                  <ChevronRight
                    className={`h-3.5 w-3.5 transition ${chapterCollapsed ? "" : "rotate-90"}`}
                  />
                </button>
                <span>{t("Chapter {{n}}", { n: chapterIndex + 1 })}</span>
                {chapter.name.trim() !== topicName.trim() ? (
                  <h2>{chapter.name}</h2>
                ) : (
                  <span className="flex-1" />
                )}
                {(chapterPlan.strategy || chapterPlan.minutes > 0) && (
                  // Auxiliary, so it never takes width from the chapter name:
                  // beside the heading on wide screens, on its own line (after
                  // the progress count) when the row cannot hold both.
                  <div
                    className="order-last mt-0.5 w-full min-w-0 truncate text-[11px] font-normal text-[var(--muted-foreground)]/80 sm:order-none sm:mt-0 sm:w-auto sm:max-w-[42%]"
                    title={chapterPlan.strategy || undefined}
                  >
                    {chapterPlanLine}
                  </div>
                )}
                <span>
                  {chapter.mastered}/{chapter.total}
                </span>
              </div>
              {/* The ability this chapter delivers. A bare noun tells a learner
                  nothing about why these waypoints belong together, and this
                  sentence is also the contract the tutor may revise them
                  against — so it is worth the second line. */}
              {!chapterCollapsed && chapter.objective.trim() && (
                <p className="-mt-1 px-2.5 pb-1.5 text-[12px] leading-5 text-[var(--muted-foreground)]">
                  {chapter.objective}
                </p>
              )}
            </header>
            {!chapterCollapsed && (
            <div>
              {chapter.sections.map((section) => {
                const sectionKey = `${chapter.id}/${section.id}`;
                const sectionCollapsed = collapsedSections.has(sectionKey);
                const showSection = !section.implicit;
                return (
                  <div key={section.id} className="dt-outline-section">
                    {showSection && (
                      <div className="dt-outline-section-head">
                        <button
                          type="button"
                          onClick={() =>
                            toggleIn(setCollapsedSections, collapsedSections, sectionKey)
                          }
                          aria-expanded={!sectionCollapsed}
                          className="-ml-1 flex min-w-0 flex-1 items-center gap-1 rounded px-1 py-0.5 text-left text-[11px] font-medium text-[var(--muted-foreground)] hover:bg-[var(--accent)] hover:text-[var(--foreground)]"
                        >
                          <ChevronRight
                            className={`h-3 w-3 shrink-0 transition ${
                              sectionCollapsed ? "" : "rotate-90"
                            }`}
                          />
                          <span className="truncate">{section.name || t("Untitled section")}</span>
                        </button>
                        <span className="shrink-0 text-[10.5px] tabular-nums text-[var(--muted-foreground)]">
                          {section.mastered}/{section.total}
                        </span>
                      </div>
                    )}
                    {!sectionCollapsed && (
                      <ul>
                        {section.knowledge_points.map((point) => {
                          const selected = point.id === selectedId;
                          const current = point.id === nextId;
                          return (
                            <li key={point.id}>
                              <button
                                type="button"
                                onClick={() => onSelect(selected ? null : point.id)}
                                aria-pressed={selected}
                                className={`dt-panel-row ${showSection ? "dt-panel-row-nested" : ""}`}
                              >
                                <StatusMark point={point} />
                                <span
                                  className={`min-w-0 flex-1 truncate text-[13px] ${
                                    point.status === "new"
                                      ? "text-[var(--muted-foreground)]"
                                      : "text-[var(--foreground)]"
                                  }`}
                                >
                                  {point.name}
                                </span>
                                {current && (
                                  <span className="shrink-0 rounded-full bg-[var(--primary)]/10 px-2 py-0.5 text-[10px] font-semibold text-[var(--primary)]">
                                    {t("Next")}
                                  </span>
                                )}
                                <span className="hidden shrink-0 text-[11px] text-[var(--muted-foreground)] sm:inline">
                                  {statusLabel(point, t)}
                                </span>
                                <ChevronRight
                                  className={`h-3.5 w-3.5 shrink-0 text-[var(--muted-foreground)] transition ${
                                    selected ? "rotate-90" : ""
                                  }`}
                                />
                              </button>
                              {selected && (
                                <ObjectiveDrawer
                                  key={point.id}
                                  pathId={topic.path_id}
                                  objectiveId={point.id}
                                  // [local patch: P-055] Rendered from the
                                  // topic payload, so it is already on screen
                                  // while the evidence request is in flight.
                                  plan={teachingPlanPoint(
                                    topic.teaching_plan,
                                    point.id,
                                  )}
                                  revision={revision}
                                  zh={zh}
                                  onClose={() => onSelect(null)}
                                  onOverride={onOverride}
                                />
                              )}
                            </li>
                          );
                        })}
                        {section.knowledge_points.length === 0 && (
                          <li className="px-2.5 py-1.5 text-[11px] text-[var(--muted-foreground)]">
                            {t("No knowledge points yet")}
                          </li>
                        )}
                      </ul>
                    )}
                  </div>
                );
              })}
            </div>
            )}
          </div>
        </div>
        );
      })}
    </section>
  );
}

function ObjectiveDrawer({
  pathId,
  objectiveId,
  plan,
  revision,
  zh,
  onClose,
  onOverride,
}: {
  pathId: string;
  objectiveId: string;
  /** [local patch: P-055] This objective's teaching plan, if it has one. */
  plan: TeachingPlanPoint | null;
  revision: number;
  zh: boolean;
  onClose: () => void;
  onOverride: (
    objectiveId: string,
    mastered: boolean,
    note: string,
  ) => Promise<void>;
}) {
  const { t } = useTranslation();
  const [report, setReport] = useState<ObjectiveReport | null>(null);
  const [noteOpen, setNoteOpen] = useState(false);
  const [note, setNote] = useState("");
  const [busy, setBusy] = useState(false);
  const [error, setError] = useState<string | null>(null);

  useEffect(() => {
    const controller = new AbortController();
    fetchObjectiveReport(pathId, objectiveId, { signal: controller.signal })
      .then(setReport)
      .catch(() => {
        if (!controller.signal.aborted)
          setError(t("Evidence could not be loaded"));
      });
    return () => controller.abort();
  }, [objectiveId, pathId, revision, t]);

  const applyOverride = async (mastered: boolean) => {
    setBusy(true);
    setError(null);
    try {
      await onOverride(objectiveId, mastered, note);
      setNoteOpen(false);
    } catch (reason) {
      setError(reason instanceof Error ? reason.message : t("Update failed"));
    } finally {
      setBusy(false);
    }
  };

  return (
    <aside className="dt-outline-drawer">
      {hasPointPlan(plan) && <PointPlanBlock plan={plan} />}
      {!report ? (
        <div className="flex min-h-32 items-center justify-center text-[var(--muted-foreground)]">
          {error ? error : <Loader2 className="h-5 w-5 animate-spin" />}
        </div>
      ) : (
        <>
          <div className="flex items-start justify-between gap-4">
            <div>
              <div className="flex items-center gap-2 text-[11px] text-[var(--muted-foreground)]">
                <span>{knowledgeTypeLabel(report.type, t)}</span>
                {report.mastery_source === "learner" && (
                  <span className="inline-flex items-center gap-1 rounded-full bg-[var(--muted-foreground)]/10 px-2 py-0.5 text-[var(--muted-foreground)]">
                    <Sparkles className="h-3 w-3" />
                    {t("Confirmed by you")}
                  </span>
                )}
              </div>
            </div>
            <button
              type="button"
              onClick={onClose}
              className="rounded-lg px-2 py-1 text-[11px] text-[var(--muted-foreground)] hover:bg-[var(--accent)]"
            >
              {t("Collapse")}
            </button>
          </div>
          <ObjectiveDetail report={report} zh={zh} />

          {!report.assessed_mastered && (
            <div className="mt-5 pt-1">
              {report.mastery_source === "learner" ? (
                <div className="flex flex-wrap items-center justify-between gap-3">
                  <div className="text-xs leading-5 text-[var(--muted-foreground)]">
                    {t(
                      "Marked as known by you; assessed evidence is unchanged.",
                    )}
                  </div>
                  <button
                    type="button"
                    onClick={() => void applyOverride(false)}
                    disabled={busy}
                    className="inline-flex h-9 items-center gap-2 rounded-xl border border-[var(--border)] px-3 text-xs font-medium hover:bg-[var(--accent)] disabled:opacity-50"
                  >
                    {busy ? (
                      <Loader2 className="h-3.5 w-3.5 animate-spin" />
                    ) : (
                      <Undo2 className="h-3.5 w-3.5" />
                    )}
                    {t("Return to assessment")}
                  </button>
                </div>
              ) : noteOpen ? (
                <div>
                  <label className="text-xs font-medium text-[var(--foreground)]">
                    {t("Optional: why are you skipping this?")}
                    <textarea
                      autoFocus
                      value={note}
                      onChange={(event) => setNote(event.target.value)}
                      rows={2}
                      maxLength={500}
                      className="mt-2 w-full resize-none rounded-xl border border-[var(--input)] bg-[var(--background)] p-3 text-xs outline-none focus:border-[var(--ring)]"
                    />
                  </label>
                  <div className="mt-2 flex justify-end gap-2">
                    <button
                      type="button"
                      onClick={() => setNoteOpen(false)}
                      className="h-9 rounded-xl px-3 text-xs text-[var(--muted-foreground)] hover:bg-[var(--accent)]"
                    >
                      {t("Cancel")}
                    </button>
                    <button
                      type="button"
                      onClick={() => void applyOverride(true)}
                      disabled={busy}
                      className="inline-flex h-9 items-center gap-2 rounded-xl bg-[var(--primary)] px-3 text-xs font-medium text-[var(--primary-foreground)] disabled:opacity-50"
                    >
                      {busy && <Loader2 className="h-3.5 w-3.5 animate-spin" />}
                      {t("Confirm mastery")}
                    </button>
                  </div>
                </div>
              ) : (
                <button
                  type="button"
                  onClick={() => setNoteOpen(true)}
                  className="inline-flex h-9 items-center gap-2 rounded-xl border border-[var(--border)] px-3 text-xs font-medium hover:bg-[var(--accent)]"
                >
                  <LockKeyhole className="h-3.5 w-3.5" />
                  {t("I already know this — advance")}
                </button>
              )}
              {error && <p className="mt-2 text-xs text-red-600">{error}</p>}
            </div>
          )}
        </>
      )}
    </aside>
  );
}

/**
 * What this lesson is meant to cover. [local patch: P-055]
 *
 * Advisory, not evidence: it says what the tutor will teach and how far, so it
 * sits above the report in quieter type. Never rendered empty — a point without
 * an entry keeps the drawer exactly as it was.
 */
function PointPlanBlock({ plan }: { plan: TeachingPlanPoint }) {
  const { t } = useTranslation();
  const summary = plan.summary?.trim() ?? "";
  const criteria = plan.mastery_criteria?.trim() ?? "";
  const note = plan.note?.trim() ?? "";
  const minutes = plan.minutes && plan.minutes > 0 ? plan.minutes : 0;

  return (
    <div className="mb-3.5 rounded-xl bg-[var(--background)]/55 px-3 py-2.5">
      <div className="flex items-center gap-2">
        <span className="text-[10px] font-medium uppercase tracking-[0.14em] text-[var(--muted-foreground)]/65">
          {t("This lesson")}
        </span>
        {plan.depth && (
          <span className="rounded-full bg-[var(--primary)]/10 px-1.5 py-px text-[10px] font-medium text-[var(--primary)]">
            {teachingDepthLabel(plan.depth, t)}
          </span>
        )}
        {minutes > 0 && (
          <span className="ml-auto shrink-0 text-[10.5px] tabular-nums text-[var(--muted-foreground)]/70">
            {t("{{count}} min", { count: minutes })}
          </span>
        )}
      </div>
      {summary && (
        <p className="mt-1.5 text-[12px] leading-5 text-[var(--foreground)]/85">
          {summary}
        </p>
      )}
      {criteria && (
        <p className="mt-1.5 text-[11px] leading-[17px] text-[var(--muted-foreground)]">
          <span className="font-medium text-[var(--foreground)]/70">
            {t("Mastery criteria")}
          </span>
          <span aria-hidden> · </span>
          {criteria}
        </p>
      )}
      {note && (
        <p className="mt-1 text-[11px] leading-[17px] text-[var(--muted-foreground)]">
          <span className="font-medium text-[var(--foreground)]/70">
            {t("Teaching note")}
          </span>
          <span aria-hidden> · </span>
          {note}
        </p>
      )}
    </div>
  );
}
