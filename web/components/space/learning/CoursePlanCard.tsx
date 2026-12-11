"use client";

/**
 * The course plan, as one quiet disclosure. [local patch: P-055]
 *
 * It sits above the outline on the topic page, so it has to read as context
 * for the course rather than as another thing to work through: a single
 * collapsed line naming the plan, the course's own overview as the preview,
 * and the rest one click away. Everything it shows is course-level — per
 * chapter and per point, the plan appears where those things live.
 *
 * Renders nothing at all when the plan has no course-level content: an empty
 * shell would say "there was a plan here and it is missing", which for an old
 * path is simply untrue.
 */

import { useState } from "react";
import { useTranslation } from "react-i18next";
import { BookOpen, ChevronDown } from "lucide-react";

import type {
  TeachingPlanCourse,
  TeachingPlanPayload,
  TeachingPlanView,
} from "@/lib/learning-api";
import { hasCoursePlan, teachingPlanCourse } from "@/lib/teaching-plan";

function PlanRow({
  label,
  children,
}: {
  label: string;
  children: React.ReactNode;
}) {
  return (
    <div>
      <div className="text-[10px] font-medium uppercase tracking-[0.14em] text-[var(--muted-foreground)]/65">
        {label}
      </div>
      <div className="mt-1 text-[12.5px] leading-6 text-[var(--foreground)]/85">
        {children}
      </div>
    </div>
  );
}

function CoursePlanBody({ course }: { course: TeachingPlanCourse }) {
  const { t } = useTranslation();
  const overview = course.overview?.trim() ?? "";
  const strategy = course.strategy?.trim() ?? "";
  const completion = course.completion?.trim() ?? "";
  const assessment = (course.assessment ?? []).filter((item) =>
    Boolean(item?.trim()),
  );

  return (
    <div className="max-h-[38vh] space-y-3.5 overflow-y-auto px-4 pb-4 pt-0.5">
      {overview && (
        <PlanRow label={t("Course overview")}>{overview}</PlanRow>
      )}
      {strategy && (
        <PlanRow label={t("Teaching strategy")}>{strategy}</PlanRow>
      )}
      {assessment.length > 0 && (
        <PlanRow label={t("How it's assessed")}>
          <ul className="list-disc space-y-0.5 pl-4 marker:text-[var(--muted-foreground)]/60">
            {assessment.map((item) => (
              <li key={item}>{item}</li>
            ))}
          </ul>
        </PlanRow>
      )}
      {completion && (
        <PlanRow label={t("Done when")}>{completion}</PlanRow>
      )}
    </div>
  );
}

export function CoursePlanCard({
  plan,
  defaultOpen = false,
  className = "",
}: {
  plan: TeachingPlanView | TeachingPlanPayload | null | undefined;
  /** Open on first paint — only for a surface where it is the subject. */
  defaultOpen?: boolean;
  className?: string;
}) {
  const { t } = useTranslation();
  const [open, setOpen] = useState(defaultOpen);
  const course = teachingPlanCourse(plan);
  if (!hasCoursePlan(course)) return null;

  // The preview line doubles as the reason to open the card: the course's own
  // framing, or the strategy when it has no overview.
  const preview =
    course.overview?.trim() || course.strategy?.trim() || t("How this course is taught");

  return (
    <details
      open={open}
      onToggle={(event) => setOpen((event.currentTarget as HTMLDetailsElement).open)}
      className={`group overflow-hidden rounded-[18px] bg-[var(--muted-foreground)]/[0.05] ${className}`}
    >
      <summary className="flex cursor-pointer list-none items-center gap-2.5 px-4 py-3 [&::-webkit-details-marker]:hidden">
        <BookOpen className="h-3.5 w-3.5 shrink-0 text-[var(--primary)]" />
        <span className="shrink-0 text-[12px] font-medium text-[var(--foreground)]">
          {t("Course plan")}
        </span>
        <span className="min-w-0 flex-1 truncate text-[11.5px] text-[var(--muted-foreground)]">
          {preview}
        </span>
        <ChevronDown
          className={`h-3.5 w-3.5 shrink-0 text-[var(--muted-foreground)] transition ${
            open ? "rotate-180" : ""
          }`}
        />
      </summary>
      <CoursePlanBody course={course} />
    </details>
  );
}
