"""A model's words for a tool call, read back into OpenAI's `tool_calls`
(`daemon/api/tools.py`), whole and as a stream."""

from __future__ import annotations

import json

from daemon.api.tools import ToolStream, as_template_takes, offered, parse

NAMES = {"get_weather", "add"}


def _args(call) -> dict:
    return json.loads(call.arguments)


def test_a_hermes_call_after_some_words_is_both():
    said, calls = parse(
        'Let me check.\n<tool_call>\n{"name": "get_weather", "arguments": {"city": "Kathmandu"}}\n'
        "</tool_call>", NAMES)
    assert said == "Let me check.\n"
    assert [(c.name, _args(c)) for c in calls] == [("get_weather", {"city": "Kathmandu"})]
    assert calls[0].id.startswith("call_")


def test_two_hermes_calls_are_two():
    text = ('<tool_call>{"name": "add", "arguments": {"a": 1, "b": 2}}</tool_call>\n'
            '<tool_call>{"name": "add", "arguments": {"a": 3, "b": 4}}</tool_call>')
    said, calls = parse(text, NAMES)
    assert said == "" and [_args(c) for c in calls] == [{"a": 1, "b": 2}, {"a": 3, "b": 4}]
    assert calls[0].id != calls[1].id


def test_llama_and_mistral_json_answers_are_calls():
    # Llama 3 writes `parameters`; Mistral and Phi write a list.
    _, calls = parse('{"name": "add", "parameters": {"a": 1, "b": 2}}', NAMES)
    assert [(c.name, _args(c)) for c in calls] == [("add", {"a": 1, "b": 2})]
    _, calls = parse(' [{"name": "add", "arguments": {"a": 1}}, '
                     '{"name": "get_weather", "arguments": {"city": "Pokhara"}}]', NAMES)
    assert [c.name for c in calls] == ["add", "get_weather"]


def test_arguments_written_as_a_string_are_read_as_the_object_they_spell():
    _, calls = parse('{"name": "add", "arguments": "{\\"a\\": 1}"}', NAMES)
    assert _args(calls[0]) == {"a": 1}


def test_what_only_looks_like_a_call_is_given_back_as_text():
    for text in ('<tool_call>{"name": "add", "arguments": {"a": 1</tool_call>',
                 '<tool_call>{"name": "rm_rf", "arguments": {}}</tool_call>',
                 '{"answer": 42}', "[1, 2, 3]", '{"name": "add", "arguments": [1]}',
                 "Plain words."):
        assert parse(text, NAMES) == (text, []), text


def test_a_stream_shows_words_at_once_and_holds_a_call_until_the_end():
    s = ToolStream(NAMES)
    shown = [s.push(p) for p in ["Let me ", "check.", "\n<tool", "_call>\n{\"name\": \"add\", ",
                                 "\"arguments\": {\"a\": 1}}\n</tool_call>"]]
    assert shown == ["Let me ", "check.", "\n", "", ""]
    rest, calls = s.finish()
    assert rest == "" and [(c.name, _args(c)) for c in calls] == [("add", {"a": 1})]


def test_a_stream_that_only_nearly_opened_a_call_shows_everything():
    s = ToolStream(NAMES)
    shown = [s.push(p) for p in ["a <tool", "box> b"]]
    assert "".join(shown) == "a <toolbox> b"
    assert s.finish() == ("", [])


def test_a_stream_that_opens_with_json_holds_it_and_gives_back_text_if_it_was_not_a_call():
    s = ToolStream(NAMES)
    assert [s.push(p) for p in ["  ", '{"name": "add",', ' "arguments": {}}']] == ["", "", ""]
    rest, calls = s.finish()
    assert rest == "" and calls[0].name == "add"
    s = ToolStream(NAMES)
    assert [s.push(p) for p in ["{not", " json}"]] == ["", ""]
    assert s.finish() == ("{not json}", [])


def test_what_a_template_is_given():
    tool = {"type": "function", "function": {"name": "add", "parameters": {"type": "object"}}}
    given = offered([tool])
    assert not isinstance(given, str)
    assert given[1] == {"add"}
    assert given[0][0]["function"] == {"name": "add", "description": "",
                                       "parameters": {"type": "object"}}
    assert "not a function tool" in str(offered([{"type": "function"}]))
    assert "two tools have one name" in str(offered([tool, tool]))
    assert "longer than 64" in str(offered([{"type": "function", "function": {"name": "x" * 65}}]))
    # A call the assistant made, with its arguments as the object templates write.
    m = as_template_takes({"role": "assistant", "content": "", "tool_calls": [
        {"id": "call_1", "type": "function", "function": {"name": "add", "arguments": '{"a": 1}'}}]})
    assert m["tool_calls"][0]["function"] == {"name": "add", "arguments": {"a": 1}}
    assert m["tool_calls"][0]["id"] == "call_1"
