from __future__ import annotations

import json
from typing import Any

from langchain_core.messages import AIMessage, HumanMessage, ToolMessage

from evaluation.schemas import RetrievedContext


def _tool_payload(content: Any) -> dict[str, Any] | None:
    if isinstance(content, dict):
        return content
    if isinstance(content, list):
        text = "\n".join(
            part.get("text", "") for part in content
            if isinstance(part, dict) and part.get("type", "text") == "text"
        )
    elif isinstance(content, str):
        text = content
    else:
        return None
    try:
        payload = json.loads(text)
    except (TypeError, ValueError):
        return None
    return payload if isinstance(payload, dict) else None


def capture_for_latest_answer(messages: list[Any]) -> tuple[AIMessage | None, list[RetrievedContext]]:
    """Extract this invocation's final answer and its corresponding RAG tool result."""
    latest_user_index = next(
        (index for index in range(len(messages) - 1, -1, -1) if isinstance(messages[index], HumanMessage)),
        -1,
    )
    if latest_user_index < 0:
        return None, []

    answer = next(
        (
            message for message in reversed(messages[latest_user_index + 1:])
            if isinstance(message, AIMessage) and message.content and not message.tool_calls
        ),
        None,
    )
    if answer is None:
        return None, []

    contexts: list[RetrievedContext] = []
    for message in messages[latest_user_index + 1:]:
        if not isinstance(message, ToolMessage):
            continue
        if message.name and message.name != "rag_tool":
            continue
        payload = _tool_payload(message.content)
        if not payload or not isinstance(payload.get("context"), list):
            continue
        raw_contexts = payload["context"]
        raw_metadata = payload.get("metadata", [])
        for index, content in enumerate(raw_contexts):
            if not isinstance(content, str):
                continue
            metadata = raw_metadata[index] if index < len(raw_metadata) else {}
            contexts.append(RetrievedContext(
                content=content,
                metadata=metadata if isinstance(metadata, dict) else {},
            ))
    return answer, contexts
