# Vendored from mlx-lm 0.31.3 (mlx_lm/tool_parsers/mistral.py).
# Copyright © 2026 Apple Inc.

import json
from typing import Any

import regex as re

# Mistral emits two official tool-call shapes after the [TOOL_CALLS] marker:
#   - v11/tekken tokenizer: ``name[ARGS]{json}`` (Mistral-Small-3.x, Devstral)
#   - classic v3 tokenizer: a JSON array ``[{"name": ..., "arguments": ...}]``
#     (Mistral-7B-v0.3, Mixtral, Ministral-8B)
_tool_header = re.compile(r"\s*([\w.-]+)\[ARGS\]\s*")

tool_call_start = "[TOOL_CALLS]"
tool_call_end = ""


def parse_tool_call(text: str, tools: Any | None = None):
    text = text.strip().removeprefix(tool_call_start).removesuffix("</s>").rstrip()
    match = _tool_header.match(text)
    if match is not None:
        # Tekken can put several calls on one line. Only look for the next
        # marker after a complete JSON object, since strings may contain it.
        decoder = json.JSONDecoder()
        calls = []
        while match is not None:
            arguments, end = decoder.raw_decode(text, match.end())
            if not isinstance(arguments, dict):
                raise ValueError("Mistral tool arguments must be an object")
            calls.append(dict(name=match.group(1), arguments=arguments))
            tail = text[end:].lstrip()
            if not tail:
                return calls[0] if len(calls) == 1 else calls
            if not tail.startswith(tool_call_start):
                break
            text = tail.removeprefix(tool_call_start)
            match = _tool_header.match(text)
        raise ValueError(f"Invalid continuation of Mistral tool call: {tail}")

    try:
        parsed = json.loads(text)
    except json.JSONDecodeError as exc:
        raise ValueError(f"Could not parse tool call from: {text}") from exc

    calls = parsed if isinstance(parsed, list) else [parsed]
    if calls and all(isinstance(c, dict) and "name" in c for c in calls):
        return [dict(name=c["name"], arguments=c.get("arguments", {})) for c in calls]
    raise ValueError(f"Could not parse tool call from: {text}")
