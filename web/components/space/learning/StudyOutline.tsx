"use client";

/**
 * The study screen's outline rail.
 *
 * Same information as ``ModuleOutline`` on the topic page, at a tenth of the
 * weight: this one sits beside a conversation, so it has to read as
 * peripheral. It borrows that page's state language — fill → ring → outline,
 * never hue alone — and drops everything else: no card, no tinted number
 * chips, no dashed rules. What structure remains is one hairline rail per
 * module, which is enough to say "these belong together" without drawing a
 * second box inside a column that is already bounded.
 */

import { useEffect, useMemo, useRef, useState } from "react";
import { ChevronRight, ChevronsLeft, ChevronsRight } from "lucide-react";
import { useTranslation } from "react-i18next";
import Tooltip from "@/shared/ui/Tooltip";

import { fetchObjectiveReport } from "@/lib/learning-api";
import type {
  MapKnowledgePoint,
  MasteryTopic,
  ObjectiveReport,
  TeachingPlanPoint,
} from "@/lib/learning-api";
import { outlineChapters } from "@/lib/mastery-outline";
import {
  hasPointPlan,
  teachingDepthLabel,
  teachingPlanPoint,
} from "@/lib/teaching-plan";

/** 6px dot on the rail: filled = mastered, ring = current, hollow = ahead. */
function PointMark({
  point,
  current,
  justMastered,
}: {
  point: MapKnowledgePoint;
  current: boolean;
  /** Crossed into mastered moments ago — replay the transition. */
  justMastered: boolean;
}) {
  if (point.status === "mastered") {
    return (
      <span
        className={`h-[7px] w-[7px] rounded-full bg-[var(--primary)] ${
          justMastered ? "mastery-just-mastered-dot" : ""
        }`}
      />
    );
  }
  if (current) {
    return (
      <span className="h-[7px] w-[7px] rounded-full bg-[var(--background)] ring-2 ring-[var(--primary)]" />
    );
  }
  return (
    <span
      className={`h-[7px] w-[7px] rounded-full border ${
        point.status === "learning"
          ? "border-[var(--primary)]/60"
          : "border-[var(--muted-foreground)]/35"
      }`}
    />
  );
}

export function StudyOutline({
  topic,
  currentPointId,
  justMasteredId,
  collapsed,
  onToggleCollapsed,
  selectedPointId = null,
  onSelectPoint,
}: {
  topic: MasteryTopic;
  /** The waypoint the tutor is on — highlighted, never a link. */
  currentPointId: string;
  /** Knowledge point that just cleared its gate, for the arrival animation. */
  justMasteredId?: string | null;
  collapsed: boolean;
  onToggleCollapsed: () => void;
  /**
   * [local patch: P-056] The point whose plan is open in place, if any.
   * Callers that pass nothing keep the rail read-only.
   */
  selectedPointId?: string | null;
  /**
   * [local patch: P-056] Given, every point becomes a control that opens its
   * own plan under the row. Omitted, the rail renders exactly as it did
   * before: a read-out beside a conversation, not a menu.
   */
  onSelectPoint?: (id: string | null) => void;
}) {
  const { t } = useTranslation();
  const { mastered, total } = topic.map.counts;
  const chapters = useMemo(() => outlineChapters(topic.map), [topic.map]);

  // Collapsed state keeps the toggle in the same real estate rather than
  // moving it up into the header, where a lone icon among several others
  // read as decoration, not a control — the outline's own edge is where a
  // learner already looks to bring it back.
  if (collapsed) {
    return (
      <button
        type="button"
        onClick={onToggleCollapsed}
        aria-label={t("Show outline")}
        className={`flex h-full w-full flex-col items-center gap-2.5 pt-4 text-[var(--muted-foreground)] transition-colors hover:bg-[var(--muted)]/50 hover:text-[var(--foreground)] ${
          justMasteredId ? "mastery-just-mastered-strip" : ""
        }`}
      >
        <ChevronsRight className="h-4 w-4" />
        <span
          className="text-[10px] font-medium uppercase tracking-[0.16em]"
          style={{ writingMode: "vertical-rl" }}
        >
          {t("Outline")}
        </span>
      </button>
    );
  }

  return (
    <nav aria-label={t("Outline")} className="pb-10">
      <div className="flex items-center justify-between gap-2">
        <span className="text-[10px] font-medium uppercase tracking-[0.16em] text-[var(--muted-foreground)]/70">
          {t("Outline")}
        </span>
        <div className="flex items-center gap-2">
          <span className="text-[10.5px] tabular-nums text-[var(--muted-foreground)]/55">
            {mastered}/{total}
          </span>
          <Tooltip label={t("Hide outline")}>
            <button
              type="button"
              onClick={onToggleCollapsed}
              aria-label={t("Hide outline")}
              className="flex h-5 w-5 items-center justify-center rounded text-[var(--muted-foreground)]/50 transition-colors hover:bg-[var(--muted)]/60 hover:text-[var(--foreground)]"
            >
              <ChevronsLeft className="h-3.5 w-3.5" />
            </button>
          </Tooltip>
        </div>
      </div>

      <div className="mt-5 space-y-6">
        {chapters.map((chapter, index) => (
          <section key={chapter.id}>
            <div className="flex items-baseline gap-2">
              <span className="w-[18px] shrink-0 text-[10.5px] font-medium tabular-nums text-[var(--muted-foreground)]/45">
                {String(index + 1).padStart(2, "0")}
              </span>
              <h2 className="min-w-0 text-[12.5px] font-semibold leading-5 text-[var(--foreground)]">
                {chapter.name}
              </h2>
            </div>

            {chapter.sections.map((section) => (
                <div key={section.id}>
                  {/* A section is a heading inside the chapter, never a gate:
                      it carries only its summed progress. */}
                  {!section.implicit && (
                    <div className="mt-1.5 flex items-baseline gap-2 pl-[18px]">
                      <span className="min-w-0 flex-1 truncate text-[11px] font-medium text-[var(--muted-foreground)]/70">
                        {section.name || t("Untitled section")}
                      </span>
                      <span className="shrink-0 text-[10px] tabular-nums text-[var(--muted-foreground)]/45">
                        {section.mastered}/{section.total}
                      </span>
                    </div>
                  )}
                  {/* The rail is the section's spine — one continuous hairline
                      behind the dots, rather than a border on every row. */}
                  <ul className="relative mt-1.5 before:absolute before:bottom-[14px] before:left-[21px] before:top-[14px] before:w-px before:bg-[var(--border)]">
                    {section.knowledge_points.map((point) => {
                      const current = point.id === currentPointId;
                      const justMastered = point.id === justMasteredId;
                      // [local patch: P-056] Where the rail is given a
                      // selection handler, a row is a control and one of them
                      // may be open. Without one, both stay false and this
                      // column renders as it always has.
                      const interactive = Boolean(onSelectPoint);
                      const expanded = interactive && point.id === selectedPointId;
                      const selectPoint = onSelectPoint;
                      const pointPlan = teachingPlanPoint(
                        topic.teaching_plan,
                        point.id,
                      );
                      // [local patch: P-055] One line of context, and only on
                      // the waypoint the tutor is on: the rail has to stay a
                      // rail, not become a second outline.
                      // [local patch: P-056] …except while that row is open:
                      // the block below already prints the same sentence, in
                      // full, and a truncated copy above it reads as a bug.
                      const summary =
                        current && !expanded
                          ? pointPlan?.summary?.trim() ?? ""
                          : "";
                      // Tint, then affordance, are decided separately so a row
                      // never carries two background colours at once — the
                      // current row already has one, and two arbitrary-value
                      // `bg-` utilities resolve by stylesheet order, not by
                      // which one came last in the class list.
                      const rowTint = justMastered
                        ? "mastery-just-mastered-row"
                        : current
                          ? "bg-[color-mix(in_srgb,var(--primary)_7%,transparent)]"
                          : "";
                      const rowLayout =
                        "flex items-start gap-2 rounded-md py-[5px] pl-[18px] pr-2";
                      // A 1px inset ring is the one affordance that layers
                      // over every state this row can be in — hover on plain
                      // rows, held open on the open one — without touching the
                      // tint above it.
                      const rowAffordance = expanded
                        ? "ring-1 ring-inset ring-[color-mix(in_srgb,var(--primary)_30%,transparent)]"
                        : "hover:ring-1 hover:ring-inset hover:ring-[color-mix(in_srgb,var(--primary)_20%,transparent)]";
                      const rowBody = (
                        <>
                          <span
                            className={`relative z-[1] flex h-[18px] w-[7px] shrink-0 items-center justify-center ${
                              justMastered ? "mastery-just-mastered-halo" : ""
                            }`}
                          >
                            <PointMark
                              point={point}
                              current={current}
                              justMastered={justMastered}
                            />
                          </span>
                          <div
                            className={`min-w-0 text-[12px] leading-[18px] transition-colors duration-500 ${
                              justMastered
                                ? "font-medium text-[var(--foreground)]"
                                : current
                                  ? "font-medium text-[var(--foreground)]"
                                  : point.status === "mastered"
                                    ? "text-[var(--muted-foreground)]/75"
                                    : "text-[var(--muted-foreground)]"
                            }`}
                          >
                            <span className="block">{point.name}</span>
                            {summary && (
                              <span className="mt-0.5 block truncate text-[10.5px] font-normal leading-[15px] text-[var(--muted-foreground)]/65">
                                {summary}
                              </span>
                            )}
                          </div>
                          {/* [local patch: P-056] Hidden until the row is
                              hovered or open: the rail's job is the list, and
                              a column of chevrons would claim width the names
                              need. Opacity, not a translucent colour — an
                              alpha modifier on a `var(--…)` colour emits no
                              rule at all, so it would have shown permanently. */}
                          {interactive && (
                            <ChevronRight
                              aria-hidden
                              className={`mt-[3px] h-3 w-3 shrink-0 text-[var(--muted-foreground)] transition ${
                                expanded
                                  ? "rotate-90 opacity-70"
                                  : "opacity-0 group-hover:opacity-60"
                              }`}
                            />
                          )}
                        </>
                      );
                      return (
                        <li key={point.id} className="relative">
                          {selectPoint ? (
                            <button
                              type="button"
                              onClick={() =>
                                selectPoint(expanded ? null : point.id)
                              }
                              aria-pressed={expanded}
                              aria-expanded={expanded}
                              className={`${rowLayout} ${rowTint} group w-full text-left transition-[background-color,box-shadow] ${rowAffordance}`}
                            >
                              {rowBody}
                            </button>
                          ) : (
                            <div className={`${rowLayout} ${rowTint}`}>
                              {rowBody}
                            </div>
                          )}
                          {expanded && (
                            <PointPeek
                              pathId={topic.path_id}
                              pointId={point.id}
                              plan={pointPlan}
                            />
                          )}
                        </li>
                      );
                    })}
                  </ul>
                </div>
              ))}
            </section>
          ))}
      </div>
    </nav>
  );
}

/**
 * A point's plan, opened inside the rail. [local patch: P-056]
 *
 * The topic page answers this with a drawer, because there it has a page to
 * give away. Here the column is 252px beside a conversation, so this is the
 * same plan in its smallest readable form: how far the tutor takes the point,
 * what it covers, what "learned" means, and where the point stands now. It is
 * built to be glanced at mid-turn and closed again, not read.
 */
function PointPeek({
  pathId,
  pointId,
  plan,
}: {
  pathId: string;
  pointId: string;
  /** [local patch: P-055] This point's plan entry, when it has one. */
  plan: TeachingPlanPoint | null;
}) {
  const { t } = useTranslation();
  const ref = useRef<HTMLDivElement>(null);
  const [report, setReport] = useState<ObjectiveReport | null>(null);
  const [failed, setFailed] = useState(false);

  useEffect(() => {
    const controller = new AbortController();
    fetchObjectiveReport(pathId, pointId, { signal: controller.signal })
      .then(setReport)
      .catch(() => {
        // Never silent: the row promised a status line, so a failed request
        // says so rather than leaving a blank space to be misread as "none".
        if (!controller.signal.aborted) setFailed(true);
      });
    return () => controller.abort();
  }, [pathId, pointId]);

  // The rail is its own scroll container, so "nearest" is the whole job: it
  // moves the column only when the block landed out of view, and never by more
  // than it has to. Re-run once the evidence arrives, because the status line
  // is the last line of the block.
  useEffect(() => {
    ref.current?.scrollIntoView?.({ block: "nearest" });
  }, [report, failed]);

  const hasPlan = hasPointPlan(plan);
  const summary = plan?.summary?.trim() ?? "";
  const criteria = plan?.mastery_criteria?.trim() ?? "";
  const minutes = plan?.minutes && plan.minutes > 0 ? plan.minutes : 0;

  return (
    <div
      ref={ref}
      className="mb-1 ml-[18px] mr-2 mt-0.5 rounded-md bg-[color-mix(in_srgb,var(--primary)_4%,transparent)] px-2 py-1.5"
    >
      {hasPlan ? (
        <>
          {(plan?.depth || summary || minutes > 0) && (
            <div className="flex flex-wrap items-baseline gap-x-1.5 gap-y-1">
              {/* [local patch: P-056] Reuses the P-055 key rather than a second
                  name for the same idea. */}
              <span className="text-[10px] font-medium uppercase tracking-[0.12em] text-[var(--muted-foreground)]">
                {t("This lesson")}
              </span>
              {plan?.depth && (
                // Plain primary type rather than the drawer's pill: at 10px in
                // a 170px column a filled chip competes with the name above it.
                <span className="text-[10px] font-medium text-[var(--primary)]">
                  {teachingDepthLabel(plan.depth, t)}
                </span>
              )}
              {minutes > 0 && (
                <span className="ml-auto text-[10px] tabular-nums text-[var(--muted-foreground)]">
                  {t("{{count}} min", { count: minutes })}
                </span>
              )}
            </div>
          )}
          {summary && (
            // No truncation here: this is the reason the row was opened.
            <p className="mt-1 break-words text-[11.5px] leading-[17px] text-[var(--foreground)]">
              {summary}
            </p>
          )}
          {criteria && (
            <p className="mt-1 break-words text-[11px] leading-[16px] text-[var(--muted-foreground)]">
              <span className="font-medium text-[var(--foreground)]">
                {t("Mastery criteria")}
              </span>
              <span aria-hidden> · </span>
              {criteria}
            </p>
          )}
        </>
      ) : (
        // [local patch: P-056] After P-055 a point can genuinely arrive without
        // a plan entry. Saying that is information; an empty box is not.
        <p className="text-[11px] leading-[16px] text-[var(--muted-foreground)]">
          该知识点尚未写教学计划
        </p>
      )}

      <p className="mt-1 break-words text-[11px] leading-[16px] tabular-nums text-[var(--muted-foreground)]">
        {report ? (
          <>
            {/* [local patch: P-056] 尚无 locale key（未掌握/已掌握/尝试/门槛），
                先按中文硬编码，待并入 i18n 后替换为 t()。 */}
            {`状态：${report.mastered ? "已掌握" : "未掌握"}`}
            <span aria-hidden> · </span>
            {`尝试 ${report.attempts.length} 次`}
            <span aria-hidden> · </span>
            {`门槛 ${report.threshold}`}
          </>
        ) : failed ? (
          t("Evidence could not be loaded")
        ) : (
          t("Loading…")
        )}
      </p>
    </div>
  );
}

