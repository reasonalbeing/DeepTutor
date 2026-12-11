// [local patch: P-023] Keystroke hot-path regressions for ComposerInput:
// popup fast paths, stable slash-command arrays, IME value sync and the
// imperative handle. No production API was widened for testability.
import { act, fireEvent, render, screen } from "@testing-library/react";
import { createRef } from "react";
import { expect, it, vi } from "vitest";

import {
  ComposerInput,
  type ComposerInputHandle,
  atMentionQuery,
  matchingSlashCommands,
  shouldOpenAtPopup,
  shouldOpenSlashPopup,
} from "@/components/chat/home/ComposerInput";

vi.mock("react-i18next", () => ({
  useTranslation: () => ({ t: (key: string) => key }),
}));

function renderComposer({
  agentMention = false,
  withRef = false,
}: { agentMention?: boolean; withRef?: boolean } = {}) {
  const ref = createRef<ComposerInputHandle>();
  const onSend = vi.fn();
  const onInputChange = vi.fn();
  const onSelectAgent = vi.fn();
  const onOpenPersonaSelector = vi.fn();
  const onReplyLanguageChange = vi.fn();

  render(
    <ComposerInput
      ref={withRef ? ref : undefined}
      textareaRef={createRef<HTMLTextAreaElement>()}
      isVisualizeMode={false}
      canSendEmpty={false}
      onSend={onSend}
      onInputChange={onInputChange}
      onPaste={vi.fn()}
      selectedCounts={{
        attachments: 0,
        knowledge: 0,
        chatHistory: 0,
        myAgents: 0,
        books: 0,
        reading: 0,
        notebooks: 0,
        questionBank: 0,
        persona: 0,
        memory: 0,
      }}
      knowledgeAvailable={false}
      personaAvailable={false}
      connectedAgents={agentMention ? [{ name: "coder" }] : undefined}
      onSelectAgent={agentMention ? onSelectAgent : undefined}
      onSelectAttach={vi.fn()}
      onSelectNotebookPicker={vi.fn()}
      onSelectBookPicker={vi.fn()}
      onSelectHistoryPicker={vi.fn()}
      onSelectQuestionBankPicker={vi.fn()}
      onSelectPersonaPicker={vi.fn()}
      onSelectMemoryPicker={vi.fn()}
      onOpenPersonaSelector={onOpenPersonaSelector}
      replyLanguageDefaultLabel="English"
      onReplyLanguageChange={onReplyLanguageChange}
    />,
  );

  return {
    ref,
    input: screen.getByRole("textbox") as HTMLTextAreaElement,
    onSend,
    onInputChange,
    onSelectAgent,
    onOpenPersonaSelector,
  };
}

it("reuses one empty slash array and skips regex work for ordinary text", () => {
  // Same shared reference for any text that cannot start a slash command.
  const first = matchingSlashCommands("hello world", 11);
  const second = matchingSlashCommands("hello worl", 10);
  expect(first).toHaveLength(0);
  expect(first).toBe(second);
  expect(shouldOpenSlashPopup("hello world", 11)).toBe(false);

  // An @ after the caret, or absent entirely, cannot open the mention popup.
  expect(shouldOpenAtPopup("hello world", 11)).toBe(false);
  expect(atMentionQuery("hello world", 11)).toBe("");
  expect(shouldOpenAtPopup("hi @agent there", 2)).toBe(false);
  expect(atMentionQuery("hi @agent there", 2)).toBe("");

  // The real triggers are unchanged.
  expect(matchingSlashCommands("/language", 9)).toEqual(["language"]);
  expect(shouldOpenSlashPopup("/p", 2)).toBe(true);
  expect(shouldOpenAtPopup("hello @ag", 9)).toBe(true);
  expect(atMentionQuery("hello @ag", 9)).toBe("ag");
});

it("keeps popups closed on ordinary typing and opens them for / and @", () => {
  const { input, onInputChange } = renderComposer({ agentMention: true });

  fireEvent.change(input, { target: { value: "A plain sentence about nothing" } });
  expect(screen.queryByRole("listbox", { name: "Commands" })).not.toBeInTheDocument();
  expect(screen.queryByRole("listbox", { name: "Talk to an agent" })).not.toBeInTheDocument();
  expect(onInputChange).toHaveBeenLastCalledWith("A plain sentence about nothing");

  fireEvent.change(input, { target: { value: "/" } });
  expect(screen.getByRole("listbox", { name: "Commands" })).toBeInTheDocument();
  fireEvent.change(input, { target: { value: "hello @" } });
  expect(screen.queryByRole("listbox", { name: "Commands" })).not.toBeInTheDocument();
  expect(screen.getByRole("listbox", { name: "Talk to an agent" })).toBeInTheDocument();
});

it("reopens the slash list after a command cleared it (cache stays in sync)", () => {
  const { input, onOpenPersonaSelector } = renderComposer();

  fireEvent.change(input, { target: { value: "/" } });
  expect(screen.getByRole("listbox", { name: "Commands" })).toBeInTheDocument();
  fireEvent.keyDown(input, { key: "Enter" });
  expect(onOpenPersonaSelector).toHaveBeenCalledOnce();
  expect(input).toHaveValue("");
  expect(screen.queryByRole("listbox", { name: "Commands" })).not.toBeInTheDocument();

  fireEvent.change(input, { target: { value: "/" } });
  expect(screen.getByRole("listbox", { name: "Commands" })).toBeInTheDocument();
});

it("keeps value sync and the composition guard intact across IME events", () => {
  const { input, onInputChange, onSend } = renderComposer();

  fireEvent.compositionStart(input, { data: "ni" });
  fireEvent.change(input, { target: { value: "你" } });
  expect(input).toHaveValue("你");
  expect(onInputChange).toHaveBeenLastCalledWith("你");
  fireEvent.keyDown(input, { key: "Enter" });
  expect(onSend).not.toHaveBeenCalled();

  fireEvent.compositionEnd(input, { data: "你好" });
  fireEvent.change(input, { target: { value: "你好" } });
  expect(input).toHaveValue("你好");
  expect(onInputChange).toHaveBeenLastCalledWith("你好");
  expect(onSend).not.toHaveBeenCalled();
});

it("still supports external prefill and send-then-clear", () => {
  const { ref, input, onInputChange, onSend } = renderComposer({ withRef: true });

  act(() => ref.current?.setValue("prefilled draft"));
  expect(input).toHaveValue("prefilled draft");
  expect(onInputChange).toHaveBeenLastCalledWith("prefilled draft");
  expect(ref.current?.getValue()).toBe("prefilled draft");

  fireEvent.keyDown(input, { key: "Enter" });
  expect(onSend).toHaveBeenCalledWith("prefilled draft");
  expect(input).toHaveValue("");
  expect(onInputChange).toHaveBeenLastCalledWith("");

  act(() => ref.current?.setValue("second draft"));
  act(() => ref.current?.clear());
  expect(input).toHaveValue("");
  expect(onInputChange).toHaveBeenLastCalledWith("");
});
