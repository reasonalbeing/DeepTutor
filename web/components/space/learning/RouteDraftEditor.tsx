"use client";

import { ArrowDown, ArrowUp, Plus, Trash2, X } from "lucide-react";
import { useMemo } from "react";

import type { ModuleInit, ModuleInitSection, TopicDraft } from "@/lib/learning-api";
import { randomUuid } from "@/lib/random-uuid";
import { useTranslation } from "react-i18next";

import {
  addRouteSection,
  chapterPointsOf,
  moveRouteModule,
  moveRouteSection,
  moveRouteSectionWaypoint,
  normalizeRouteModules,
  removeRouteSection,
  routeDraftIssues,
} from "./route-draft";

function draftId(kind: "region" | "waypoint" | "section"): string {
  return `draft_${kind}_${randomUuid()}`;
}

/**
 * Chapters an outline may hold when the server has not said otherwise.
 *
 * The server scales its own limit with the material selected (a fourteen-
 * document library earns fourteen chapters), and this editor must not be the
 * thing that refuses to add the fourteenth. Sections and knowledge points are
 * not capped here: the outline grows with the subject.
 */
const DEFAULT_MODULE_LIMIT = 8;
const MAX_MODULE_LIMIT = 20;

export function RouteDraftEditor({
  draft,
  onChange,
  compact = false,
  showDescription = true,
  moduleLimit,
}: {
  draft: TopicDraft;
  onChange: (draft: TopicDraft) => void;
  compact?: boolean;
  showDescription?: boolean;
  /** From the draft the server generated; falls back to the classic cap. */
  moduleLimit?: number;
}) {
  const { t } = useTranslation();
  const issues = routeDraftIssues(draft);
  const cap = Math.min(
    MAX_MODULE_LIMIT,
    Math.max(DEFAULT_MODULE_LIMIT, moduleLimit || DEFAULT_MODULE_LIMIT),
  );
  // Rendering works on the canonical shape so a legacy, section-less draft
  // still shows its one implicit section without a separate code path.
  const modules = useMemo(() => normalizeRouteModules(draft.modules), [draft.modules]);

  const updateModules = (next: ModuleInit[]) =>
    onChange({ ...draft, modules: normalizeRouteModules(next) });
  const updateModule = (index: number, module: ModuleInit) => {
    const next = [...modules];
    next[index] = module;
    updateModules(next);
  };
  const updateSection = (
    moduleIndex: number,
    sectionIndex: number,
    section: ModuleInitSection,
  ) => {
    const chapter = modules[moduleIndex];
    if (!chapter) return;
    const sections = [...(chapter.sections ?? [])];
    sections[sectionIndex] = section;
    updateModule(moduleIndex, { ...chapter, sections });
  };
  const removeModule = (index: number) =>
    updateModules(modules.filter((_, moduleIndex) => moduleIndex !== index));
  const addModule = () => {
    const index = modules.length;
    const moduleId = draftId("region");
    updateModules([
      ...modules,
      {
        id: moduleId,
        name: t("New chapter {{n}}", { n: index + 1 }),
        order: index,
        knowledge_points: [
          {
            id: draftId("waypoint"),
            name: t("New knowledge point"),
            type: "concept",
            module_id: moduleId,
          },
        ],
      },
    ]);
  };
  const splitChapter = (moduleIndex: number) =>
    onChange(addRouteSection(draft, moduleIndex));
  const dropSection = (moduleIndex: number, sectionIndex: number) =>
    onChange(removeRouteSection(draft, moduleIndex, sectionIndex));
  const reorderSection = (moduleIndex: number, from: number, to: number) =>
    onChange(moveRouteSection(draft, moduleIndex, from, to));

  const moduleHasIssue = (moduleIndex: number, code: string) =>
    issues.some(
      (issue) => "moduleIndex" in issue && issue.moduleIndex === moduleIndex && issue.code === code,
    );
  const sectionHasIssue = (moduleIndex: number, sectionIndex: number, code: string) =>
    issues.some(
      (issue) =>
        "sectionIndex" in issue &&
        issue.moduleIndex === moduleIndex &&
        issue.sectionIndex === sectionIndex &&
        issue.code === code,
    );
  const waypointHasIssue = (
    moduleIndex: number,
    sectionIndex: number,
    waypointIndex: number,
  ) =>
    issues.some(
      (issue) =>
        issue.code === "blank_waypoint" &&
        issue.moduleIndex === moduleIndex &&
        issue.sectionIndex === sectionIndex &&
        issue.waypointIndex === waypointIndex,
    );

  return (
    <div>
      {!compact && (
        <>
          <h3 className="text-lg font-semibold text-[var(--foreground)]">
            {t("Review and adjust the chapters")}
          </h3>
          <p className="mt-1 text-sm leading-6 text-[var(--muted-foreground)]">
            {t(
              "Chapters organize the subject into sections; knowledge points are the units you study, master and review. A chapter's progress is the sum of its points — nothing is gated at chapter or section level. Up/down controls make the order editable by keyboard as well as pointer.",
            )}
          </p>
        </>
      )}
      {showDescription && (
        <label
          className={`${compact ? "" : "mt-5"} block text-xs font-medium text-[var(--foreground)]`}
        >
          {t("Map description")}
          <textarea
            value={draft.description}
            onChange={(event) => onChange({ ...draft, description: event.target.value })}
            maxLength={500}
            rows={compact ? 2 : 3}
            className="mt-2 w-full resize-none rounded-lg border border-[var(--input)] bg-[var(--background)] px-3 py-2.5 text-sm leading-5 outline-none focus:border-[var(--ring)] focus:ring-2 focus:ring-[var(--ring)]/15"
          />
        </label>
      )}
      {issues.some((issue) => issue.code === "no_regions") && (
        <p role="alert" className="mt-4 text-xs font-medium text-red-600">
          {t("Keep at least one chapter.")}
        </p>
      )}
      <div className="mt-5 space-y-3">
        {modules.map((module, moduleIndex) => {
          const blankRegion = moduleHasIssue(moduleIndex, "blank_region");
          const emptyRegion = moduleHasIssue(moduleIndex, "no_waypoints");
          const sections = module.sections ?? [];
          return (
            <div
              key={module.id}
              className={`rounded-lg border bg-[var(--background)] p-3.5 ${
                blankRegion || emptyRegion ? "border-red-500/45" : "border-[var(--border)]"
              }`}
            >
              <div className="flex items-center gap-2">
                <span className="flex h-6 w-6 shrink-0 items-center justify-center rounded-lg bg-[var(--primary)]/10 text-[11px] font-semibold text-[var(--primary)]">
                  {moduleIndex + 1}
                </span>
                <input
                  aria-label={t("Chapter {{n}} name", { n: moduleIndex + 1 })}
                  aria-invalid={blankRegion}
                  value={module.name}
                  onChange={(event) => updateModule(moduleIndex, { ...module, name: event.target.value })}
                  maxLength={200}
                  className="h-9 min-w-0 flex-1 rounded-lg border border-transparent bg-transparent px-2 text-sm font-semibold outline-none hover:border-[var(--border)] focus:border-[var(--ring)] aria-[invalid=true]:border-red-500/50"
                />
                <OrderButtons
                  index={moduleIndex}
                  count={modules.length}
                  upLabel={t("Move chapter “{{name}}” up", { name: module.name || moduleIndex + 1 })}
                  downLabel={t("Move chapter “{{name}}” down", {
                    name: module.name || moduleIndex + 1,
                  })}
                  onMove={(to) => onChange(moveRouteModule(draft, moduleIndex, to))}
                />
                <button
                  type="button"
                  onClick={() => removeModule(moduleIndex)}
                  disabled={modules.length === 1}
                  aria-label={t("Remove chapter “{{name}}”", {
                    name: module.name || moduleIndex + 1,
                  })}
                  className="rounded-lg p-2 text-[var(--muted-foreground)] hover:bg-red-500/10 hover:text-red-600 disabled:opacity-30"
                >
                  <Trash2 className="h-3.5 w-3.5" />
                </button>
              </div>
              {blankRegion && (
                <p className="ml-8 mt-1 text-[11px] text-red-600">
                  {t("Chapter name cannot be blank.")}
                </p>
              )}

              <div className="mt-2 space-y-2 sm:pl-8">
                {sections.map((section, sectionIndex) => {
                  const blankSection = !section.implicit && sectionHasIssue(moduleIndex, sectionIndex, "blank_section");
                  const emptySection =
                    !section.implicit &&
                    sectionHasIssue(moduleIndex, sectionIndex, "no_section_points");
                  return (
                    <div key={section.id}>
                      {!section.implicit && (
                        <div className="flex items-center gap-1.5">
                          <span className="h-2 w-2 shrink-0 rounded-sm border border-[var(--primary)]/50" />
                          <input
                            aria-label={t("Section {{n}} name in chapter {{chapter}}", {
                              n: sectionIndex + 1,
                              chapter: moduleIndex + 1,
                            })}
                            aria-invalid={blankSection}
                            value={section.name}
                            onChange={(event) =>
                              updateSection(moduleIndex, sectionIndex, {
                                ...section,
                                name: event.target.value,
                                implicit: false,
                              })
                            }
                            placeholder={t("Section name")}
                            maxLength={200}
                            className="h-8 min-w-0 flex-1 rounded-lg border border-transparent bg-transparent px-2 text-xs font-medium outline-none hover:border-[var(--border)] focus:border-[var(--ring)] aria-[invalid=true]:border-red-500/50"
                          />
                          <OrderButtons
                            index={sectionIndex}
                            count={sections.length}
                            upLabel={t("Move section “{{name}}” up", {
                              name: section.name || sectionIndex + 1,
                            })}
                            downLabel={t("Move section “{{name}}” down", {
                              name: section.name || sectionIndex + 1,
                            })}
                            onMove={(to) => reorderSection(moduleIndex, sectionIndex, to)}
                          />
                          <button
                            type="button"
                            onClick={() => dropSection(moduleIndex, sectionIndex)}
                            disabled={sections.length <= 1}
                            aria-label={t("Remove section “{{name}}”", {
                              name: section.name || sectionIndex + 1,
                            })}
                            className="rounded-md p-1.5 text-[var(--muted-foreground)] hover:text-red-600 disabled:opacity-25"
                          >
                            <X className="h-3 w-3" />
                          </button>
                        </div>
                      )}
                      {blankSection && (
                        <p className="mt-1 pl-4 text-[11px] text-red-600">
                          {t("Section name cannot be blank.")}
                        </p>
                      )}

                      <div className={section.implicit ? "space-y-1.5" : "mt-1 space-y-1.5 sm:pl-5"}>
                        {section.knowledge_points.map((point, pointIndex) => {
                          const blankWaypoint = waypointHasIssue(
                            moduleIndex,
                            sectionIndex,
                            pointIndex,
                          );
                          return (
                            <div
                              key={point.id}
                              className="flex flex-wrap items-center gap-1.5 sm:flex-nowrap sm:gap-2"
                            >
                              <span className="h-2 w-2 shrink-0 rounded-full border-2 border-[var(--primary)]/60" />
                              <input
                                aria-label={t(
                                  "Knowledge point {{point}} name in chapter {{region}}",
                                  { point: pointIndex + 1, region: moduleIndex + 1 },
                                )}
                                aria-invalid={blankWaypoint}
                                value={point.name}
                                onChange={(event) => {
                                  const knowledgePoints = [...section.knowledge_points];
                                  knowledgePoints[pointIndex] = {
                                    ...point,
                                    name: event.target.value,
                                  };
                                  updateSection(moduleIndex, sectionIndex, {
                                    ...section,
                                    knowledge_points: knowledgePoints,
                                  });
                                }}
                                maxLength={200}
                                className="h-8 min-w-[12rem] flex-1 rounded-lg border border-transparent bg-transparent px-2 text-xs outline-none hover:border-[var(--border)] focus:border-[var(--ring)] aria-[invalid=true]:border-red-500/50"
                              />
                              <select
                                aria-label={t("Type for “{{name}}”", {
                                  name: point.name || pointIndex + 1,
                                })}
                                value={point.type}
                                onChange={(event) => {
                                  const knowledgePoints = [...section.knowledge_points];
                                  knowledgePoints[pointIndex] = {
                                    ...point,
                                    type: event.target.value,
                                  };
                                  updateSection(moduleIndex, sectionIndex, {
                                    ...section,
                                    knowledge_points: knowledgePoints,
                                  });
                                }}
                                className="h-8 rounded-lg border border-[var(--border)] bg-[var(--card)] px-2 text-[11px] text-[var(--muted-foreground)] outline-none"
                              >
                                <option value="concept">{t("Concept")}</option>
                                <option value="memory">{t("Memory")}</option>
                                <option value="procedure">{t("Procedure")}</option>
                                <option value="design">{t("Design")}</option>
                              </select>
                              <OrderButtons
                                index={pointIndex}
                                count={section.knowledge_points.length}
                                upLabel={t("Move “{{name}}” up", {
                                  name: point.name || pointIndex + 1,
                                })}
                                downLabel={t("Move “{{name}}” down", {
                                  name: point.name || pointIndex + 1,
                                })}
                                onMove={(to) =>
                                  onChange(
                                    moveRouteSectionWaypoint(
                                      draft,
                                      moduleIndex,
                                      sectionIndex,
                                      pointIndex,
                                      to,
                                    ),
                                  )
                                }
                              />
                              <button
                                type="button"
                                onClick={() =>
                                  updateSection(moduleIndex, sectionIndex, {
                                    ...section,
                                    knowledge_points: section.knowledge_points.filter(
                                      (_, index) => index !== pointIndex,
                                    ),
                                  })
                                }
                                disabled={chapterPointsOf(module).length === 1}
                                aria-label={t("Remove “{{name}}”", {
                                  name: point.name || pointIndex + 1,
                                })}
                                className="rounded-md p-1.5 text-[var(--muted-foreground)] hover:text-red-600 disabled:opacity-25"
                              >
                                <X className="h-3 w-3" />
                              </button>
                              {blankWaypoint && (
                                <p className="w-full pl-4 text-[11px] text-red-600">
                                  {t("Knowledge point name cannot be blank.")}
                                </p>
                              )}
                            </div>
                          );
                        })}
                        {emptySection && (
                          <p role="alert" className="text-[11px] text-red-600">
                            {t("Every section needs at least one knowledge point.")}
                          </p>
                        )}
                        <button
                          type="button"
                          onClick={() =>
                            updateSection(moduleIndex, sectionIndex, {
                              ...section,
                              knowledge_points: [
                                ...section.knowledge_points,
                                {
                                  id: draftId("waypoint"),
                                  name: t("New knowledge point"),
                                  type: "concept",
                                  module_id: module.id,
                                },
                              ],
                            })
                          }
                          className="mt-1 inline-flex items-center gap-1.5 rounded-lg px-2 py-1.5 text-xs text-[var(--primary)] hover:bg-[var(--primary)]/[0.06]"
                        >
                          <Plus className="h-3 w-3" />
                          {t("Add knowledge point")}
                        </button>
                      </div>
                    </div>
                  );
                })}

                {emptyRegion && (
                  <p role="alert" className="text-[11px] text-red-600">
                    {t("Every chapter needs at least one knowledge point.")}
                  </p>
                )}
                <button
                  type="button"
                  onClick={() => splitChapter(moduleIndex)}
                  className="inline-flex items-center gap-1.5 rounded-lg px-2 py-1.5 text-xs text-[var(--muted-foreground)] hover:bg-[var(--accent)] hover:text-[var(--foreground)]"
                >
                  <Plus className="h-3 w-3" />
                  {t("Add outline section")}
                </button>
              </div>
            </div>
          );
        })}
      </div>
      {modules.length < cap && (
        <button
          type="button"
          onClick={addModule}
          className="mt-3 inline-flex h-9 items-center gap-2 rounded-xl border border-dashed border-[var(--border)] px-3 text-xs text-[var(--muted-foreground)] hover:border-[var(--primary)]/50 hover:text-[var(--foreground)]"
        >
          <Plus className="h-3.5 w-3.5" />
          {t("Add outline chapter")}
        </button>
      )}
    </div>
  );
}

function OrderButtons({
  index,
  count,
  upLabel,
  downLabel,
  onMove,
}: {
  index: number;
  count: number;
  upLabel: string;
  downLabel: string;
  onMove: (index: number) => void;
}) {
  return (
    <span className="inline-flex shrink-0 rounded-lg border border-[var(--border)] bg-[var(--card)]">
      <button
        type="button"
        onClick={() => onMove(index - 1)}
        disabled={index === 0}
        aria-label={upLabel}
        className="p-1.5 text-[var(--muted-foreground)] hover:text-[var(--foreground)] disabled:opacity-25"
      >
        <ArrowUp className="h-3 w-3" />
      </button>
      <button
        type="button"
        onClick={() => onMove(index + 1)}
        disabled={index === count - 1}
        aria-label={downLabel}
        className="border-l border-[var(--border)] p-1.5 text-[var(--muted-foreground)] hover:text-[var(--foreground)] disabled:opacity-25"
      >
        <ArrowDown className="h-3 w-3" />
      </button>
    </span>
  );
}
