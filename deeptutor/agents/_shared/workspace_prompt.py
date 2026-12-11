"""Model-facing description of the user Content Workspace.

Two artifacts live here and they have different cache contracts:

* :func:`workspace_system_note` — the standing workspace rules. In the chat
  loop this text is replayed as a runtime snapshot that is part of the cached
  prompt prefix, so it must be **byte-identical across the turns of a
  session**. It therefore never names the per-turn output folder; it points at
  the current user message for the exact path instead.
* :func:`workspace_turn_note` — the per-turn writable path. Turn-level state
  may only enter the request *after* the cached prefix, so the chat loop
  appends this line to the trailing user message, which is fresh bytes on
  every turn.
"""

from __future__ import annotations

from deeptutor.core.context import UnifiedContext


def workspace_system_note(
    context: UnifiedContext,
    *,
    language: str,
    allow_export: bool = False,
    state_turn_path: bool = True,
) -> str:
    """Describe only logical workspace paths; never expose host paths.

    ``state_turn_path=True`` (pipelines that build a fresh prompt per phase)
    embeds the exact turn output folder. ``state_turn_path=False`` (the
    replayed chat-loop snapshot) keeps the note byte-stable across turns and
    defers the exact path to :func:`workspace_turn_note`.
    """
    workspace = context.runtime.workspace
    if workspace is None:
        return ""
    output = workspace.logical_output_dir
    if language.lower().startswith("zh"):
        writable = (
            f"本轮唯一默认可写目录是 `{output}/`；"
            if state_turn_path
            else (
                "本轮唯一默认可写目录是 outputs/ 下为本轮新建的专属文件夹；"
                "本轮的确切 workspace 相对路径已在当前用户消息中给出。"
            )
        )
        export = (
            "若用户明确要求把产物写到 outputs/ 之外，使用 workspace_export 请求一次性授权；"
            "不要尝试绕过授权。"
            if allow_export
            else "不要写入 outputs/ 之外的位置。"
        )
        return (
            "[用户 Workspace]\n"
            "你可以用 workspace_list、workspace_search 和 workspace_read 查看用户允许读取的文件。"
            "在声称本地文件不可用前，必须先使用这些工具确认。\n"
            f"{writable}所有新建、下载、解压、代码和生成素材都必须"
            "保存在其中。不要暴露或猜测宿主机绝对路径。\n"
            "exec 代码需读取 workspace 中已有的二进制文件时，用环境变量 "
            "DEEPTUTOR_WORKSPACE_ROOT 与 workspace 工具返回的精确相对路径拼接；"
            "不要输出该环境变量的值。\n"
            "要让用户打开文件，先调用 workspace_present，再在 Markdown 中使用它返回的精确相对"
            f"路径。不要直接粘贴内部下载 URL。{export}\n"
            # [local patch: P-048] inline image display contract
            "要在回复中直接展示工作区图片（图文并茂的讲解），必须在本轮回复里完成三步："
            "先确保图片已保存在工作区；再调用 workspace_present 发布（items[].path 填工作区相对路径，"
            "可选 title 与 caption）；最后在希望图片出现的那一行写 Markdown 图片语法 "
            "`![简明说明](workspace_present 返回的精确相对路径)`。"
            "图片可以出现在正文任意位置，一次回复可以插多张，不必堆在结尾。"
            "只有经 workspace_present 发布过的文件才会内联显示；只写路径或只写普通链接不算。"
            "引用之前轮次生成过的图片时，必须在本轮重新调用 workspace_present，"
            "否则本条回复没有附件，图片会显示为破图。"
            "原创插画、概念图、海报、写实场景用 imagegen；程序化图表、示意图、公式动画，"
            "或加工已有图片用 exec。只使用工具返回的相对路径，不要输出 /files/... 这类内部下载 URL。"
        )
    writable = (
        f"The only default writable directory for this turn is `{output}/`. "
        if state_turn_path
        else (
            "The only default writable directory for this turn is the turn's own output folder "
            "under `outputs/`; its exact workspace-relative path is stated in the current user "
            "message. "
        )
    )
    export = (
        "If the user explicitly asks to write a result outside outputs/, request one-time "
        "authorization with workspace_export; never try to bypass it."
        if allow_export
        else "Do not write outside outputs/."
    )
    return (
        "[User workspace]\n"
        "Use workspace_list, workspace_search, and workspace_read to inspect files the user "
        "made available. Before saying a local file is unavailable, check with these tools.\n"
        f"{writable}Save every new, "
        "downloaded, extracted, coded, or generated file there. Never expose or guess host "
        "absolute paths.\n"
        "When exec code must open an existing binary workspace file, join the "
        "DEEPTUTOR_WORKSPACE_ROOT environment variable with the exact relative path returned "
        "by a workspace tool; never print the variable's value.\n"
        "To let the user open a file, call workspace_present first, then use the exact relative "
        f"path it returns in Markdown. Never paste an internal download URL. {export}\n"
        # [local patch: P-048] inline image display contract
        "To display a workspace image inline in your reply (an illustrated explanation), do all "
        "three in the current reply: make sure the image is saved in the workspace; call "
        "workspace_present on it (items[].path takes the workspace-relative path; title and "
        "caption are optional); then put Markdown image syntax "
        "`![short description](the exact relative path workspace_present returned)` on the line "
        "where the image should appear. Images may appear anywhere in the body and one reply may "
        "include several, so do not pile them at the end. Only presented files render inline; a "
        "bare path or a plain link does not. When reusing an image generated in an earlier turn, "
        "call workspace_present again in the current turn; otherwise this reply carries no "
        "attachment and the image renders broken. Use imagegen for original illustrations, "
        "concept art, posters, or photorealistic scenes; use exec for programmatic charts, "
        "diagrams, formula animations, or editing an existing image. Use only the exact relative "
        "paths tools return; never paste an internal /files/... download URL."
    )


def workspace_turn_note(context: UnifiedContext, *, language: str) -> str:
    """The per-turn writable path, delivered after the cached prompt prefix.

    The chat loop appends this to the trailing user message. The exact path
    must never enter a replayed snapshot: its value changes every turn, and a
    changed snapshot is cut out of the middle of the replayed history, which
    would invalidate the prompt cache from that point onward. The trailing
    user message is fresh bytes on every turn, so it is the one cache-safe
    position for turn-level state.
    """
    workspace = context.runtime.workspace
    if workspace is None:
        return ""
    output = workspace.logical_output_dir
    if language.lower().startswith("zh"):
        return (
            "[本轮可写输出目录（workspace 相对路径）：`" + output + "/`。"
            "本轮新建、下载、解压、编写或生成的文件都保存在该目录下。]"
        )
    return (
        "[This turn's writable output folder (workspace-relative): `" + output + "/`. "
        "Save every new, downloaded, extracted, coded, or generated file of this turn "
        "under it.]"
    )


__all__ = ["workspace_system_note", "workspace_turn_note"]
