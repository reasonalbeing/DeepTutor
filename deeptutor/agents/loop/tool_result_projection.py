# [local patch: P-058]
"""仅用于模型请求的工具结果投影。

历史里的工具结果只要逐字符完全相同，就在**同一个 user 轮**内复用最早那份
完整结果，后续副本替换为一条自描述的 JSON 引用；持久化消息和 UI 日志不变。
这样做只压缩模型请求，不改变工具协议、消息顺序或用户轮边界。

投影规则（对应 LOCAL-PATCHES.md 的 P-058）：

* 每条消息只做浅拷贝，并且只给 ``content`` 赋新的字符串值；原消息、嵌套
  ``tool_calls``、多模态列表等一律不碰。
* 每遇到 ``role=user`` 就清空锚点、待匹配调用和本轮工具序号；第一个 user
  之前不建立共享。历史各轮与当前轮各自独立，追加新轮不会改写旧轮投影。
* ``role=tool`` 通常没有 ``name``，从最近一条 assistant 的 ``tool_calls``
  按其 ``id`` 解析；缺失、非字符串、批内重复 id、以及没有对应调用的结果都
  不参与共享。每个调用只消费第一条匹配结果，同一批里的重复结果原样保留。
  若消息自带 ``name`` 且与调用名矛盾，也原样保留。
* 只有字符串 ``content``、长度至少 512 字符、工具名相同、内容逐字符相等的
  结果才共享。键为 ``(工具名, 内容)``，每个不同值只把最早一条合法完整结果
  作为锚点，绝不把引用本身再当锚点（因此不会出现引用链）。
* ``workspace_list`` 的结果代表当前工作区快照，即使同一 user 轮内文本完全重复，
  也始终原样保留：既不建立锚点，也不替换为引用。
* 引用里的 ``tool_results_back`` 是两者在本 user 轮内的工具序号差，而不是
  绝对消息下标；快照消息会在投影前被移除，绝对下标并不可靠。
* 空/短文本、多模态内容、未匹配或有歧义的工具协议、以及已带本模块引用标记
  的内容全部保持原样；只有引用字符串确实更短时才替换。
* ``stats`` 只含数字，不记录任何工具正文。重复投影已投影的结果不会产生新的
  引用链，输出内容保持不变。
"""

from __future__ import annotations

import json
from collections import Counter
from typing import Any

_REFERENCE_KEY = "$same_tool_result"
_REFERENCE_MARKER = f'"{_REFERENCE_KEY}"'
_MIN_SHARE_CHARS = 512
_SHARE_NOTE = (
    "Exact same complete output as the earlier tool result this many tool "
    "messages before this one in the same user turn. Reuse that full output."
)


def _resolved_calls(message: dict[str, Any]) -> dict[str, str]:
    """返回本条 assistant 消息里唯一、可解析的 ``id -> 工具名`` 映射。

    批内重复 id 会让结果归属产生歧义，因此整组排除；缺失或非字符串的 id、
    缺失或非字符串的工具名同样排除。
    """
    calls = message.get("tool_calls")
    if not isinstance(calls, list) or not calls:
        return {}

    id_counts: Counter[str] = Counter()
    for call in calls:
        if not isinstance(call, dict):
            continue
        call_id = call.get("id")
        if isinstance(call_id, str) and call_id:
            id_counts[call_id] += 1

    resolved: dict[str, str] = {}
    for call in calls:
        if not isinstance(call, dict):
            continue
        call_id = call.get("id")
        if not isinstance(call_id, str) or not call_id:
            continue
        if id_counts[call_id] != 1:
            continue
        function = call.get("function")
        if not isinstance(function, dict):
            continue
        name = function.get("name")
        if not isinstance(name, str) or not name:
            continue
        resolved[call_id] = name
    return resolved


def _reference_content(anchor_id: str, tool_results_back: int) -> str:
    """构造自描述的复用引用；紧凑 JSON 尽量短于被替换的完整结果。"""
    return json.dumps(
        {
            _REFERENCE_KEY: {
                "tool_call_id": anchor_id,
                "tool_results_back": tool_results_back,
            },
            "note": _SHARE_NOTE,
        },
        ensure_ascii=False,
        separators=(",", ":"),
    )


# [local patch: P-058] 模型请求前的工具结果投影入口。
def project_tool_results_for_model(
    messages: list[dict[str, Any]],
) -> tuple[list[dict[str, Any]], dict[str, int]]:
    """返回投影后的消息副本和纯数字统计，原 ``messages`` 不被修改。"""
    projected = [dict(message) if isinstance(message, dict) else message for message in messages]
    stats = {
        "duplicate_results_omitted": 0,
        "chars_before": 0,
        "chars_after": 0,
        "chars_saved": 0,
    }

    # 只在当前 user 轮内生效的状态。
    anchors: dict[tuple[str, str], tuple[str, int]] = {}
    pending_calls: dict[str, str] = {}
    seen_user = False
    tool_ordinal = 0

    for message in projected:
        if not isinstance(message, dict):
            continue
        role = message.get("role")

        if role == "user":
            # 新的一轮：旧锚点、旧调用和旧序号都不能跨轮引用。
            seen_user = True
            anchors.clear()
            pending_calls.clear()
            tool_ordinal = 0
            continue

        if role == "assistant":
            # 最近一条 assistant 的 tool_calls 才定义结果归属；即使它没有
            # 调用，也要清掉上一批，避免把后续孤儿结果错配给更早的调用。
            pending_calls = _resolved_calls(message)
            continue

        if role != "tool":
            continue

        call_id = message.get("tool_call_id")
        call_name = pending_calls.pop(call_id, None) if isinstance(call_id, str) else None
        content = message.get("content")
        if isinstance(content, str):
            stats["chars_before"] += len(content)

        if not seen_user:
            # 第一条 user 之前没有“本轮”，不共享任何东西。
            if isinstance(content, str):
                stats["chars_after"] += len(content)
            continue

        # 序号统计本轮所有 tool 消息，包括不可共享的；引用偏移因此能按模型
        # 实际看到的工具消息数回退。
        tool_ordinal += 1
        if not isinstance(content, str):
            continue

        # 未匹配到调用、或消息自带的 name 与调用名矛盾：协议有歧义，原样保留。
        if call_name is None:
            stats["chars_after"] += len(content)
            continue
        message_name = message.get("name")
        if message_name is not None and message_name != call_name:
            stats["chars_after"] += len(content)
            continue

        # [local patch: P-058] workspace_list 是工作区快照：同轮内即使文本完全
        # 重复也原样保留，既不作锚点也不生成引用，避免模型拿旧快照当当前目录。
        if call_name == "workspace_list":
            stats["chars_after"] += len(content)
            continue

        # 已投影过的引用不能再作为锚点，否则会形成引用链；保持原样即可幂等。
        if _REFERENCE_MARKER in content:
            stats["chars_after"] += len(content)
            continue

        # 只有足够长的完整字符串结果才值得共享。
        if len(content) < _MIN_SHARE_CHARS:
            stats["chars_after"] += len(content)
            continue

        key = (call_name, content)
        anchor = anchors.get(key)
        if anchor is None:
            # 每个不同值只认最早一条合法完整结果。
            anchors[key] = (call_id, tool_ordinal)
            stats["chars_after"] += len(content)
            continue

        replacement = _reference_content(anchor[0], tool_ordinal - anchor[1])
        if len(replacement) < len(content):
            message["content"] = replacement
            stats["duplicate_results_omitted"] += 1
            stats["chars_after"] += len(replacement)
        else:
            stats["chars_after"] += len(content)

    stats["chars_saved"] = stats["chars_before"] - stats["chars_after"]
    return projected, stats


__all__ = ["project_tool_results_for_model"]
