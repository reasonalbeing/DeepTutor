import type { LearningOrigin } from "@/lib/learning-library";
import { apiUrl, apiFetch } from "./api";

/**
 * A section of a chapter (backend `module`) in an outline that is being
 * written. Optional: outlines drafted before sections existed carry their
 * points at the chapter level, and a chapter without sections is read as one
 * implicit section. Sections hold no mastery state; the points do.
 */
/** A knowledge point in an outline that is being written. */
export interface ModuleInitPoint {
  id: string;
  client_ref?: string;
  name: string;
  type: string;
  module_id: string;
  /** Section this point belongs to once the chapter is split. */
  section_id?: string;
  prerequisite_ids?: string[];
  prerequisite_refs?: string[];
  topic_source_ids?: string[];
  topic_source_refs?: string[];
}

/**
 * A section of a chapter (backend `module`) in an outline that is being
 * written. Optional: outlines drafted before sections existed carry their
 * points at the chapter level, and a chapter without sections is read as one
 * implicit section. Sections hold no mastery state; the points do.
 */
export interface ModuleInitSection {
  id: string;
  name: string;
  order: number;
  /** Synthesized by the editor for a chapter that was never split. */
  implicit?: boolean;
  knowledge_points: ModuleInitPoint[];
}

export interface ModuleInit {
  id: string;
  name: string;
  order: number;
  pass_threshold?: number;
  /**
   * Present for an outline that has not been split into sections, and used by
   * older readers. When `sections` is present this is omitted from the payload,
   * so a section-aware backend cannot count the same point twice.
   */
  knowledge_points?: ModuleInitPoint[];
  /**
   * Newer outlines group the same points under sections. When present, these
   * sections are the chapter's structure; the write contract sends `sections`
   * alone and never the flat mirror alongside it.
   */
  sections?: ModuleInitSection[];
}

export interface LearningKnowledgePoint {
  id: string;
  name: string;
  type: string;
  required_visual_tasks?: string[];
}

export interface LearningModule {
  id: string;
  name: string;
  order: number;
  pass_threshold: number;
  knowledge_points: LearningKnowledgePoint[];
}

export interface ProgressDetail {
  book_id: string;
  modules: LearningModule[];
  mastery_levels: Record<string, number>;
  current_module_id?: string;
  current_stage?: string;
  diagnostic?: unknown;
}

export async function fetchProgress(bookId: string): Promise<ProgressDetail> {
  const res = await apiFetch(apiUrl(`/api/mastery-paths/progress/${bookId}`));
  if (!res.ok) throw new Error(`Failed to fetch progress: ${res.status}`);
  return res.json() as Promise<ProgressDetail>;
}

export async function initModules(bookId: string, modules: ModuleInit[]) {
  const res = await apiFetch(
    apiUrl(`/api/mastery-paths/progress/${bookId}/init-modules`),
    {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ modules }),
    },
  );
  if (!res.ok) throw new Error(`Failed to init modules: ${res.status}`);
  return res.json();
}

// ── Mastery map (the dashboard view) ──────────────────────────────────────
// Mirrors deeptutor/learning/policy.py map_summary + next_objective.

export type ObjectiveStatus = "new" | "learning" | "mastered";

export interface MapKnowledgePoint {
  id: string;
  name: string;
  type: string;
  prerequisite_ids: string[];
  topic_source_ids: string[];
  status: ObjectiveStatus;
  mastery: number;
  mastery_source: "system" | "learner" | "";
  override_note: string;
  deferred?: boolean;
}

export interface MapSection {
  id: string;
  name: string;
  order: number;
  knowledge_points: MapKnowledgePoint[];
}

export interface MapModule {
  id: string;
  name: string;
  /**
   * What this module is for, in one sentence, written when the outline was
   * designed. Empty on outlines built before module objectives existed — every
   * reader falls back to the module name.
   */
  objective: string;
  order: number;
  mastered: number;
  total: number;
  knowledge_points: MapKnowledgePoint[];
  /**
   * Sections of this chapter, when the backend has split it. A chapter without
   * sections is read as one implicit section holding `knowledge_points`.
   */
  sections?: MapSection[];
}

export interface MasteryMap {
  /** What to call this path — see policy.path_display_name. */
  name: string;
  counts: { mastered: number; learning: number; new: number; total: number };
  due_reviews: number;
  complete: boolean;
  modules: MapModule[];
}

export interface NextStep {
  action: string;
  knowledge_point_id: string;
  knowledge_point_name: string;
  knowledge_point_type: string;
  status: string;
  gate: string;
  mastery: number;
  threshold: number;
  reason: string;
  forgetting_risk: number;
  /** The outstanding question's text, when `action` is `answer_pending`. */
  pending_prompt: string;
  /** Session that owns an outstanding question; empty for non-pending steps. */
  session_id: string;
}

export interface MasteryMapResult {
  book_id: string;
  name: string;
  path_revision: number;
  next: NextStep;
  map: MasteryMap;
}

// ── Visual learning board ─────────────────────────────────────────────────

export interface BoardCard {
  id: string;
  name: string;
  type: string;
  module_id: string;
  module_name: string;
  /** Section the card sits in, once the chapter has been split. */
  section_id?: string;
  section_name?: string;
  status: ObjectiveStatus;
  mastery_level: number;
  next_review_at: number | null;
  position: { column: number; row: number };
}

export interface BoardSectionRef {
  id: string;
  name: string;
  order: number;
}

export interface BoardModule {
  id: string;
  name: string;
  order: number;
  mastered: number;
  total: number;
  cards: BoardCard[];
  /** Section order and names, when the backend has split the chapter. */
  sections?: BoardSectionRef[];
}

export interface BoardResult {
  book_id: string;
  name: string;
  path_revision: number;
  cards: BoardCard[];
  modules: BoardModule[];
}

export async function fetchMasteryMap(
  pathId: string,
  init?: RequestInit,
): Promise<MasteryMapResult> {
  const res = await apiFetch(
    apiUrl(`/api/mastery-paths/progress/${encodeURIComponent(pathId)}/map`),
    init,
  );
  if (!res.ok) throw new Error(`Failed to fetch mastery map: ${res.status}`);
  return res.json() as Promise<MasteryMapResult>;
}

export async function fetchLearningBoard(
  pathId: string,
  init?: RequestInit,
): Promise<BoardResult> {
  const res = await apiFetch(
    apiUrl(
      `/api/mastery-paths/progress/${encodeURIComponent(pathId)}/board`,
    ),
    init,
  );
  if (!res.ok) throw new Error(`Failed to fetch learning board: ${res.status}`);
  return res.json() as Promise<BoardResult>;
}

/** Rename a path. An empty name restores the derived display name. */
export async function renameProgress(pathId: string, name: string) {
  const res = await apiFetch(
    apiUrl(`/api/mastery-paths/progress/${encodeURIComponent(pathId)}`),
    {
      method: "PATCH",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ name }),
    },
  );
  if (!res.ok) throw new Error(`Failed to rename path: ${res.status}`);
  return res.json() as Promise<{ status: string; name: string }>;
}

// ── Activity feed ─────────────────────────────────────────────────────────
// Mirrors deeptutor/learning/models.py MasteryEvent. Every committed change to
// a path emits one, numbered by the path's revision — which is what lets the
// dashboard follow along with a tutoring session running in another tab.

export interface MasteryEvent {
  id: number;
  revision: number;
  event_type: string;
  payload: Record<string, unknown>;
  session_id: string;
  turn_id: string;
  created_at: number;
}

export async function fetchProgressEvents(
  pathId: string,
  afterRevision = 0,
  init?: RequestInit,
): Promise<MasteryEvent[]> {
  const res = await apiFetch(
    apiUrl(
      `/api/mastery-paths/progress/${encodeURIComponent(pathId)}/events?after_revision=${afterRevision}`,
    ),
    init,
  );
  if (!res.ok) throw new Error(`Failed to fetch path events: ${res.status}`);
  return (await res.json()).events as MasteryEvent[];
}

// ── One objective's evidence trail ────────────────────────────────────────
// Mirrors deeptutor/learning/policy.py objective_report.

export interface ObjectiveAttempt {
  independent?: boolean;
  question_id: string;
  prompt: string;
  answer: string;
  is_correct: boolean;
  error_type: string;
  at: number;
}

export interface ObjectiveReview {
  due_at: number | null;
  interval_index: number;
  consecutive_correct: number;
  consecutive_wrong: number;
  stability: number;
  retrievability: number;
  desired_retention: number;
  lapse_count: number;
  forgetting_risk: number;
  reason: string;
  recent_failure?: boolean;
}

export interface LearningEvidence {
  knowledge_point_id: string;
  timestamp: number;
  source: string;
  assessment_type: "quiz" | "qualitative" | "review";
  result: "correct" | "incorrect" | "partial";
  quality: number | null;
  hints_used: number;
  attempt_count: number;
  confidence: number | null;
  response_time: number | null;
  session_id: string;
  turn_id: string;
  visual_context?: { task?: string; sources?: { image_url: string; url: string; source_path: string }[]; hints_used?: number };
}

export interface ObjectiveErrorRecord {
  id: string;
  error_type: string;
  status: string;
  self_attribution: string;
  retries: number;
  created_at: number;
}

export interface ObjectiveReport {
  id: string;
  name: string;
  type: string;
  module_name: string;
  status: ObjectiveStatus;
  gate: "quantitative" | "qualitative";
  mastered: boolean;
  assessed_mastered: boolean;
  explained?: { summary: string; timestamp: number };
  required_visual_tasks?: string[];
  demonstrated_visual_tasks?: string[];
  mastery_source: "system" | "learner" | "";
  override_note: string;
  mastery: number;
  threshold: number;
  attempts: ObjectiveAttempt[];
  correct_count: number;
  explanation: string;
  review: ObjectiveReview | null;
  // These fields were added after the initial objective report contract.
  // Keep them optional so older API responses and embedded consumers remain
  // readable while the current server includes both values.
  evidence?: LearningEvidence[];
  evidence_count?: number;
  errors: ObjectiveErrorRecord[];
}

export async function fetchObjectiveReport(
  pathId: string,
  objectiveId: string,
  init?: RequestInit,
): Promise<ObjectiveReport> {
  const res = await apiFetch(
    apiUrl(
      `/api/mastery-paths/progress/${encodeURIComponent(pathId)}/objectives/${encodeURIComponent(objectiveId)}`,
    ),
    init,
  );
  if (!res.ok) throw new Error(`Failed to fetch objective: ${res.status}`);
  return (await res.json()).objective as ObjectiveReport;
}

export interface ProgressSummary {
  book_id: string;
  name: string;
  modules_count: number;
  kp_count: number;
  current_stage: string;
  avg_mastery_pct: number;
  updated_at: number;
}

export interface ProgressListResult {
  summaries: ProgressSummary[];
  errors: { book_id: string; error: string }[];
}

export async function fetchAllProgress(): Promise<ProgressListResult> {
  const res = await apiFetch(apiUrl("/api/mastery-paths/progress"));
  if (!res.ok) throw new Error(`Failed to fetch all progress: ${res.status}`);
  return res.json();
}

export async function deleteProgress(bookId: string) {
  const res = await apiFetch(
    apiUrl(`/api/mastery-paths/progress/${encodeURIComponent(bookId)}`),
    { method: "DELETE" },
  );
  if (!res.ok) throw new Error(`Failed to delete progress: ${res.status}`);
  return res.json();
}

export async function redoProgress(bookId: string) {
  const res = await apiFetch(
    apiUrl(`/api/mastery-paths/progress/${encodeURIComponent(bookId)}/redo`),
    { method: "POST" },
  );
  if (!res.ok) throw new Error(`Failed to redo progress: ${res.status}`);
  return res.json();
}

/** Drop an outstanding question, keeping every mastery level already earned. */
export async function skipPendingQuestion(bookId: string) {
  const res = await apiFetch(
    apiUrl(
      `/api/mastery-paths/progress/${encodeURIComponent(bookId)}/skip-question`,
    ),
    { method: "POST" },
  );
  if (!res.ok) throw new Error(`Failed to skip question: ${res.status}`);
  return res.json();
}

export async function importFromBook(
  bookId: string,
  chapters: { title: string; knowledge_points: string[] }[],
) {
  const res = await apiFetch(
    apiUrl(
      `/api/mastery-paths/progress/${encodeURIComponent(bookId)}/import-from-book`,
    ),
    {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ chapters }),
    },
  );
  if (!res.ok) throw new Error(`Failed to import from book: ${res.status}`);
  return res.json();
}

export async function generateModulesFromNotebook(
  bookId: string,
  notebookId: string,
  records: { id: string; type: string; title: string; output: string }[],
): Promise<{ modules: ModuleInit[] }> {
  const res = await apiFetch(
    apiUrl(
      `/api/mastery-paths/progress/${encodeURIComponent(bookId)}/generate-from-notebook`,
    ),
    {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ notebook_id: notebookId, records }),
    },
  );
  if (!res.ok)
    throw new Error(`Failed to generate modules from notebook: ${res.status}`);
  return res.json();
}

// ── Mastery Path V2 product surface ──────────────────────────────────────

// Mirrors deeptutor/learning/models.py TopicSourceKind.
export type TopicSourceKind =
  | "goal"
  | "book"
  | "notebook"
  | "knowledge_base"
  | "file"
  | "chat"
  | "question_bank"
  | "cowriter"
  | "partner_group";

export interface TopicSource {
  id: string;
  kind: TopicSourceKind;
  source_id: string;
  label: string;
  excerpt: string;
  position: number;
  available: boolean;
  metadata: Record<string, unknown>;
  created_at: number;
}

export interface TopicSourceInput {
  id?: string;
  client_ref?: string;
  kind: TopicSourceKind;
  source_id?: string;
  label: string;
  excerpt?: string;
  available?: boolean;
  metadata?: Record<string, unknown>;
}

export interface TopicMetadata {
  path_id: string;
  goal: string;
  description: string;
  emoji: string;
  map_seed: number;
  status: "active" | "archived";
  created_at: number;
  updated_at: number;
}

export interface TopicReview {
  id: string;
  knowledge_point_id: string;
  knowledge_point_name: string;
  knowledge_type: string;
  /** Chapter and section labels, when the outline is split. */
  chapter_name?: string;
  section_name?: string;
  due_at: number;
  priority: number;
  due: boolean;
  forgetting_risk: number;
  reason: string;
  stability: number;
  retrievability: number;
  desired_retention: number;
  lapse_count: number;
  recent_failure: boolean;
  evidence_source?: string;
  evidence_id?: string;
}

export interface MasteryReviewSettings {
  desired_retention: number;
  scope: "path";
  strategy?: ReviewStrategy | null;
}

export type ReviewIntervalType = "memory" | "concept" | "procedure" | "design";

export interface ReviewStrategy {
  template_id: string;
  name: string;
  description: string;
  builtin: boolean;
  desired_retention: number | null;
  intervals: Record<ReviewIntervalType, number[]>;
  created_at: number;
  updated_at: number;
}

export interface ReviewStrategyInput {
  name: string;
  description?: string;
  desired_retention?: number | null;
  intervals: Record<ReviewIntervalType, number[]>;
}

// ── Teaching plan (local patch: P-055) ───────────────────────────────────
// What each objective covers and how far to take it, as authored by the tutor.
// Optional everywhere: paths built before the plan existed, and paths whose
// tutor has not written one, simply have no plan. Every field inside is
// optional too — the server clips empty ones away rather than sending blanks.

/** Bloom's revised six, as the server normalises them. */
export type TeachingDepth =
  | "recognize"
  | "explain"
  | "apply"
  | "analyze"
  | "evaluate"
  | "create";

/** One objective's plan entry. Any subset may be missing. */
export interface TeachingPlanPoint {
  /** What this lesson covers, and where its boundary is. */
  summary?: string;
  /** How far to take it — one of `TeachingDepth`. */
  depth?: string;
  /** What counts as having learned it. */
  mastery_criteria?: string;
  /** How to teach it, when the tutor wants to say. */
  note?: string;
  minutes?: number;
}

/** One chapter's plan entry. */
export interface TeachingPlanModule {
  /** How this chapter is taught overall. */
  strategy?: string;
  minutes?: number;
}

/** Course-level plan. Every field is optional and may arrive empty. */
export interface TeachingPlanCourse {
  overview?: string;
  strategy?: string;
  assessment?: string[];
  completion?: string;
}

/**
 * The read-only plan view returned on a saved topic and on a draft.
 *
 * Keys of `modules`/`points` are real ids on a saved topic. On a draft they are
 * the draft's own temporary ids, and the object must be sent back to
 * `POST /topics` unchanged — the backend remaps those ids itself.
 */
export interface TeachingPlanView {
  mode?: string;
  course?: TeachingPlanCourse;
  modules?: Record<string, TeachingPlanModule>;
  points?: Record<string, TeachingPlanPoint>;
  updated_at?: number;
}

/**
 * A draft's plan as the draft endpoint actually returns it: `TeachingPlan`'s
 * own dump, which puts the course fields at the top level instead of nesting
 * them under `course`. Passed through verbatim on confirm; readers accept
 * either shape (see `teachingPlanCourse`).
 */
export type TeachingPlanPayload = TeachingPlanView &
  Partial<TeachingPlanCourse> & { version?: number };

export interface MasteryTopic extends LearningOrigin {
  path_id: string;
  name: string;
  metadata: TopicMetadata;
  sources: TopicSource[];
  path_revision: number;
  next: NextStep;
  map: MasteryMap;
  reviews: TopicReview[];
  review_settings?: MasteryReviewSettings;
  /** Null until the tutor has asked the learner about themselves. */
  learner_profile: LearnerProfile | null;
  /** [local patch: P-055] Null on old paths and on paths without a plan. */
  teaching_plan?: TeachingPlanView | null;
  session_count: number;
  updated_at: number;
}

/** One selected document the generated outline did not account for. */
export interface TopicCoverageGap {
  /** The source it came from — a knowledge base name, or a file's own label. */
  label: string;
  document: string;
}

/**
 * How much of the learner's selected material the outline accounts for.
 *
 * `reported: false` means the model named no materials at all, so nothing can
 * be concluded — showing every document as missed would send the learner
 * regenerating an outline that may already cover them.
 */
export interface TopicCoverage {
  documents: number;
  covered: number;
  missing: TopicCoverageGap[];
  reported: boolean;
}

export interface TopicDraft {
  description: string;
  modules: ModuleInit[];
  /** Server-hydrated source states (for example KB retrieval availability). */
  sources?: TopicSourceInput[];
  /** Regions this material justifies — scales with the documents selected. */
  module_limit?: number;
  coverage?: TopicCoverage;
  /**
   * [local patch: P-055] The plan the draft authored alongside the outline.
   * Its keys are the draft's temporary ids; `createMasteryTopic` must send the
   * object back verbatim so the backend can remap them to the saved ids.
   */
  teaching_plan?: TeachingPlanPayload | null;
}

export interface GenerateTopicInput {
  name: string;
  goal: string;
  sources: TopicSourceInput[];
  /** Documents a previous draft missed, to be covered by this one. */
  must_cover?: string[];
}

export interface CreateTopicInput extends Omit<GenerateTopicInput, "name"> {
  /**
   * Optional: a goal the learner did not name is named after its own goal
   * text, server-side, and stays renameable afterwards.
   */
  name?: string;
  description?: string;
  emoji?: string;
  /** Empty when the outline is to be designed in the goal's first session. */
  modules: ModuleInit[];
  /**
   * [local patch: P-055] A draft's plan, passed through untouched: its keys are
   * the draft's temporary ids and the server remaps them onto the ids this
   * save assigns. Omit it and the new path starts with no plan.
   */
  teaching_plan?: TeachingPlanPayload | null;
}

/** Mirrors deeptutor/learning/models.py LearnerProfile. */
export interface LearnerProfile {
  prior_knowledge: string;
  target_level: string;
  time_budget: string;
  preferences: string;
  teaching_strategy?: "probe_first" | "teach_first";
  notes: string;
  updated_at: number;
}

export interface TopicSession {
  session_id: string;
  title: string;
  created_at: number;
  updated_at: number;
  status: string;
  active_turn_id: string;
  message_count: number;
  last_message: string;
  pinned: boolean;
  archived: boolean;
  has_pending_question: boolean;
}

async function masteryJson<T>(
  path: string,
  init?: RequestInit,
  action = "load mastery data",
): Promise<T> {
  const res = await apiFetch(apiUrl(path), init);
  if (!res.ok) {
    let detail = "";
    try {
      const payload = (await res.json()) as { detail?: string };
      detail = payload.detail ? `: ${payload.detail}` : "";
    } catch {
      // The status remains actionable when an upstream proxy returns HTML.
    }
    throw new Error(`Failed to ${action} (${res.status})${detail}`);
  }
  return res.json() as Promise<T>;
}

export async function fetchMasteryTopics(
  init?: RequestInit,
): Promise<MasteryTopic[]> {
  const result = await masteryJson<{ topics: MasteryTopic[] }>(
    "/api/mastery-paths/topics",
    init,
    "load topics",
  );
  if (!Array.isArray(result.topics)) {
    throw new Error(
      "Failed to load topics: the server returned an invalid response",
    );
  }
  return result.topics;
}

/** Just enough to name a topic. See ``fetchMasteryTopicIndex``. */
export interface MasteryTopicLabel {
  path_id: string;
  name: string;
  emoji: string;
}

/**
 * The id → name map, without each topic's knowledge map and source excerpts.
 *
 * The sidebar groups study conversations under their topic and reloads on
 * every stream end, so it wants the labels and nothing else; `fetchMasteryTopics`
 * would ship kilobytes per topic to render a header.
 */
export async function fetchMasteryTopicIndex(
  init?: RequestInit,
): Promise<MasteryTopicLabel[]> {
  const result = await masteryJson<{ topics: MasteryTopicLabel[] }>(
    "/api/mastery-paths/topics/index",
    init,
    "load topic index",
  );
  return Array.isArray(result.topics) ? result.topics : [];
}

/** One question the learner could ask here — "" when there is none to offer. */
export async function fetchMasteryAskHint(
  pathId: string,
  sessionId: string,
  init?: RequestInit,
): Promise<string> {
  const query = sessionId ? `?session_id=${encodeURIComponent(sessionId)}` : "";
  const result = await masteryJson<{ hint?: string }>(
    `/api/mastery-paths/topics/${encodeURIComponent(pathId)}/ask-hint${query}`,
    init,
    "load ask hint",
  );
  return typeof result.hint === "string" ? result.hint : "";
}

export function fetchMasteryTopic(
  pathId: string,
  init?: RequestInit,
): Promise<MasteryTopic> {
  return masteryJson(
    `/api/mastery-paths/topics/${encodeURIComponent(pathId)}`,
    init,
    "load topic",
  );
}

export function updateMasteryReviewSettings(
  pathId: string,
  desiredRetention: number,
): Promise<MasteryTopic> {
  return masteryJson(
    `/api/mastery-paths/topics/${encodeURIComponent(pathId)}/review-settings`,
    {
      method: "PUT",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ desired_retention: desiredRetention }),
    },
    "update review target",
  );
}

export function fetchMasteryReviewStrategies(
  init?: RequestInit,
): Promise<{ strategies: ReviewStrategy[] }> {
  return masteryJson(
    "/api/mastery-paths/review-strategies",
    init,
    "load review strategies",
  );
}

export function createMasteryReviewStrategy(
  input: ReviewStrategyInput,
): Promise<ReviewStrategy> {
  return masteryJson("/api/mastery-paths/review-strategies", {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify(input),
  }, "create review strategy");
}

export function updateMasteryReviewStrategy(
  templateId: string,
  input: ReviewStrategyInput,
): Promise<ReviewStrategy> {
  return masteryJson(
    `/api/mastery-paths/review-strategies/${encodeURIComponent(templateId)}`,
    {
      method: "PUT",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify(input),
    },
    "update review strategy",
  );
}

export function duplicateMasteryReviewStrategy(
  templateId: string,
  name: string,
): Promise<ReviewStrategy> {
  return masteryJson(
    `/api/mastery-paths/review-strategies/${encodeURIComponent(templateId)}/duplicate`,
    {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ name }),
    },
    "duplicate review strategy",
  );
}

export function deleteMasteryReviewStrategy(
  templateId: string,
): Promise<{ deleted: boolean }> {
  return masteryJson(
    `/api/mastery-paths/review-strategies/${encodeURIComponent(templateId)}`,
    { method: "DELETE" },
    "delete review strategy",
  );
}

export function bindMasteryReviewStrategy(
  pathId: string,
  templateId: string,
): Promise<MasteryTopic> {
  return masteryJson(
    `/api/mastery-paths/topics/${encodeURIComponent(pathId)}/review-strategy`,
    {
      method: "PUT",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ template_id: templateId }),
    },
    "update review strategy",
  );
}

/** Change what a conversation is doing, from the learner's own mode buttons. */
export async function setMasterySessionMode(
  pathId: string,
  sessionId: string,
  mode: string,
): Promise<{ session_id: string; mode: string }> {
  return masteryJson(
    `/api/mastery-paths/topics/${encodeURIComponent(pathId)}/sessions/${encodeURIComponent(
      sessionId,
    )}/mode`,
    {
      method: "PUT",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ mode }),
    },
  );
}

export function generateMasteryTopicDraft(
  input: GenerateTopicInput,
): Promise<TopicDraft> {
  return masteryJson(
    "/api/mastery-paths/topics/draft",
    {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify(input),
    },
    "generate learning route",
  );
}

export function createMasteryTopic(
  input: CreateTopicInput,
): Promise<MasteryTopic> {
  return masteryJson(
    "/api/mastery-paths/topics",
    {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify(input),
    },
    "create topic",
  );
}

export function updateMasteryTopicMap(
  pathId: string,
  modules: ModuleInit[],
): Promise<MasteryTopic> {
  return masteryJson(
    `/api/mastery-paths/topics/${encodeURIComponent(pathId)}/map`,
    {
      method: "PUT",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ modules }),
    },
    "update route",
  );
}

export function setMasteryObjectiveOverride(
  pathId: string,
  objectiveId: string,
  mastered: boolean,
  note = "",
): Promise<{ status: string; path_revision: number; map: MasteryMap }> {
  return masteryJson(
    `/api/mastery-paths/topics/${encodeURIComponent(pathId)}/objectives/${encodeURIComponent(objectiveId)}/override`,
    {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ mastered, note }),
    },
    mastered ? "mark objective mastered" : "restore objective assessment",
  );
}

export async function fetchMasteryTopicSessions(
  pathId: string,
  init?: RequestInit,
): Promise<TopicSession[]> {
  const result = await masteryJson<{
    path_id: string;
    sessions: TopicSession[];
  }>(
    `/api/mastery-paths/topics/${encodeURIComponent(pathId)}/sessions`,
    init,
    "load topic sessions",
  );
  if (!Array.isArray(result.sessions)) {
    throw new Error(
      "Failed to load topic sessions: the server returned an invalid response",
    );
  }
  return result.sessions;
}
