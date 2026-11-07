"""Tool calls on `/v1/chat/completions`: a model's own words for a call, read
back into OpenAI's `tool_calls`.

The tools reach the model through its own chat template on the first stage
(`daemon/models/generate.py:chat_prompt`), so each model is asked the way it
was trained to be asked. What it answers is text, in one of two shapes the
supported families write once special tokens are decoded away:

- Hermes and Qwen (Qwen2.5, Qwen3, and the models fine-tuned on their format):
  `<tool_call>{"name": ..., "arguments": {...}}</tool_call>`, one block a call,
  maybe after some words.
- Llama 3, Mistral and Phi: the whole answer is the JSON, one object or a list
  of them, with `parameters` in Llama's case. Their markers (`<|python_tag|>`,
  `[TOOL_CALLS]`, `<|tool_call|>`) are special tokens, gone before this reads.

Nothing constrains what the model writes, so an answer that only looks like a
call and does not parse is given back as the text it is, never dropped.

While a stream is going, text is held back only from where a call may have
begun: the start of `<tool_call>` or a first character that opens JSON. Once a
call begins, it is sent whole at the end, which every OpenAI client parses the
same as a call sent in pieces.
"""

from __future__ import annotations

import contextlib
import json
import secrets
from dataclasses import dataclass, field
from typing import Any

OPEN, CLOSE = "<tool_call>", "</tool_call>"


@dataclass
class Call:
    name: str
    # As OpenAI sends them: a JSON string, not an object.
    arguments: str
    id: str = field(default_factory=lambda: "call_" + secrets.token_hex(12))

    def openai(self, index: int | None = None) -> dict[str, Any]:
        out: dict[str, Any] = {
            "id": self.id, "type": "function",
            "function": {"name": self.name, "arguments": self.arguments},
        }
        return out if index is None else {"index": index, **out}


def _one(obj: Any, names: set[str]) -> Call | None:
    """`obj` as a call to one of `names`, or None if it is not one."""
    if not isinstance(obj, dict):
        return None
    if isinstance(obj.get("function"), dict):  # OpenAI's own shape, echoed
        obj = obj["function"]
    name = obj.get("name")
    args = obj.get("arguments", obj.get("parameters", {}))
    if not isinstance(name, str) or name not in names:
        return None
    if isinstance(args, str):
        try:
            args = json.loads(args) if args.strip() else {}
        except ValueError:
            return None
    if not isinstance(args, dict):
        return None
    return Call(name, json.dumps(args, ensure_ascii=False))


def _calls(obj: Any, names: set[str]) -> list[Call] | None:
    """A JSON value as one call or a list of them; None unless all of it is."""
    items = obj if isinstance(obj, list) else [obj]
    calls = [_one(o, names) for o in items]
    if not items or any(c is None for c in calls):
        return None
    return [c for c in calls if c is not None]


def parse(text: str, names: set[str]) -> tuple[str, list[Call]]:
    """`text` split into what is said before the calls, and the calls made to
    `names`. What is said is as written, blanks and all: a stream has sent
    part of it already, counted in characters.

    Returns the text unchanged and no calls when the calls in it do not parse
    or name a tool the request did not offer.
    """
    stripped = text.strip()
    if OPEN in text:
        said, _, rest = text.partition(OPEN)
        calls: list[Call] = []
        for block in (OPEN + rest).split(OPEN)[1:]:
            body = block.split(CLOSE, 1)[0].strip()
            try:
                got = _calls(json.loads(body), names)
            except ValueError:
                got = None
            if got is None:
                return text, []
            calls.extend(got)
        return said, calls
    if stripped[:1] in ("{", "["):
        try:
            got = _calls(json.loads(stripped), names)
        except ValueError:
            got = None
        if got:
            return "", got
    return text, []


class ToolStream:
    """Text pieces in; what may be shown now out, and the calls at the end."""

    def __init__(self, names: set[str]) -> None:
        self.names = names
        self.text = ""
        self.sent = 0
        # Where a call may have begun: everything from here is held.
        self.held: int | None = None

    def push(self, piece: str) -> str:
        self.text += piece
        if self.held is None:
            if not self.text.strip():
                return ""  # blanks so far: what follows may still open JSON
            if self.sent == 0 and self.text.lstrip()[:1] in ("{", "["):
                self.held = 0
            elif (at := self.text.find(OPEN, max(0, self.sent - len(OPEN)))) >= 0:
                self.held = at
        if self.held is not None:
            upto = self.held
        else:
            # The end of what is here may be the start of `<tool_call>`.
            hold = max((n for n in range(1, len(OPEN)) if self.text.endswith(OPEN[:n])), default=0)
            upto = len(self.text) - hold
        out = self.text[self.sent:upto] if upto > self.sent else ""
        self.sent = max(self.sent, upto)
        return out

    def finish(self) -> tuple[str, list[Call]]:
        """What is left to show, and the calls, once the answer has ended."""
        said, calls = parse(self.text, self.names)
        if not calls:
            return self.text[self.sent:], []
        # What was said before the first call, less what was shown already.
        return said[self.sent:] if len(said) > self.sent else "", calls


def offered(tools: list[Any]) -> tuple[list[dict[str, Any]], set[str]] | str:
    """`tools` as a chat template takes them, with their names; or what is wrong."""
    out: list[dict[str, Any]] = []
    for i, t in enumerate(tools):
        fn = t.get("function") if isinstance(t, dict) else None
        if not isinstance(t, dict) or t.get("type") != "function" or not isinstance(fn, dict):
            return f"tools[{i}] is not a function tool"
        name = fn.get("name")
        if not isinstance(name, str) or not name or len(name) > 64:
            return f"tools[{i}].function.name is missing or longer than 64 characters"
        params = fn.get("parameters", {"type": "object", "properties": {}})
        if not isinstance(params, dict):
            return f"tools[{i}].function.parameters is not an object"
        out.append({"type": "function", "function": {
            "name": name, "description": str(fn.get("description", "")), "parameters": params}})
    names = {t["function"]["name"] for t in out}
    if len(names) != len(out):
        return "two tools have one name"
    return out, names


def as_template_takes(message: dict[str, Any]) -> dict[str, Any]:
    """An OpenAI message as Hugging Face chat templates read one.

    A call's `arguments` arrive as a JSON string and the templates write them
    with `tojson`, which would quote the string again; they are given back as
    the object they spell.
    """
    calls = message.get("tool_calls")
    if not isinstance(calls, list):
        return message
    out = []
    for c in calls:
        fn = dict(c.get("function") or {}) if isinstance(c, dict) else {}
        args = fn.get("arguments")
        if isinstance(args, str):
            with contextlib.suppress(ValueError):
                fn["arguments"] = json.loads(args) if args.strip() else {}
        out.append({**(c if isinstance(c, dict) else {}), "type": "function", "function": fn})
    return {**message, "tool_calls": out}
