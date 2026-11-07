"""What a served answer shows a client as it is decoded (`TextStream`, `chat_prompt`)."""

from __future__ import annotations

import pytest

from daemon.models.generate import TextStream, chat_prompt


class Tok:
    """Each token id is a piece of text; a piece may be half a character."""

    chat_template = None

    def __init__(self, pieces: list[str]) -> None:
        self.pieces = pieces

    def decode(self, ids: list[int], skip_special_tokens: bool = True) -> str:
        return "".join(self.pieces[i] for i in ids)


def _run(pieces: list[str], stop: list[str] | None = None) -> tuple[list[str], TextStream]:
    s = TextStream(Tok(pieces), stop)
    out = []
    for i in range(len(pieces)):
        out.append(s.push(i))
        if s.stopped:
            break
    out.append(s.finish())
    return out, s


def test_pieces_add_up_to_the_text():
    out, s = _run(["Hel", "lo", ", ", "world"])
    assert out == ["Hel", "lo", ", ", "world", ""]
    assert not s.stopped


def test_half_a_character_is_held_until_it_is_whole():
    tok = Tok(["a", "�", ""])
    s = TextStream(tok)
    assert s.push(0) == "a"
    assert s.push(1) == ""
    # The next token completes it: the decoder now gives the real character.
    tok.pieces[1] = "é"
    assert s.push(2) == "é"


def test_a_stop_sequence_is_never_shown_nor_its_first_half():
    out, s = _run(["one", "\n", "Us", "er:", " two"], stop=["\nUser:"])
    assert "".join(out) == "one"
    assert s.stopped
    assert all("\n" not in piece for piece in out)


def test_what_only_looked_like_a_stop_is_released():
    out, s = _run(["one", "\n", "Us", "ual"], stop=["\nUser:"])
    assert "".join(out) == "one\nUsual"
    assert not s.stopped


def test_text_held_for_a_stop_is_released_when_the_answer_ends():
    out, _ = _run(["one", "\nUs"], stop=["\nUser:"])
    assert out == ["one", "", "\nUs"]


def test_a_model_with_no_template_gets_a_plain_transcript():
    text, templated = chat_prompt(Tok([]), [
        {"role": "system", "content": "Be brief."}, {"role": "user", "content": "Hi"}])
    assert text == "system: Be brief.\nuser: Hi\nassistant:"
    assert templated is False


def test_a_models_own_template_is_used_and_says_so():
    class Templated(Tok):
        chat_template = "x"

        def apply_chat_template(self, messages, tools, tokenize, add_generation_prompt):
            assert tokenize is False and add_generation_prompt is True and tools is None
            return "<s>" + messages[0]["content"] + "<a>"

    assert chat_prompt(Templated([]), [{"role": "user", "content": "Hi"}]) == ("<s>Hi<a>", True)


def test_tools_go_into_a_template_that_takes_them_and_are_refused_by_one_that_does_not():
    """A template that never mentions tools drops them, and the client waits
    for a call the model was never told it could make."""
    tool = [{"type": "function", "function": {"name": "f", "description": "", "parameters": {}}}]

    class Tooled(Tok):
        chat_template = "{% if tools %}{{ tools | tojson }}{% endif %}"

        def apply_chat_template(self, messages, tools, tokenize, add_generation_prompt):
            return f"tools={tools}"

    class Plain(Tooled):
        chat_template = "{{ messages }}"

    assert chat_prompt(Tooled([]), [{"role": "user", "content": "Hi"}], tool) == (f"tools={tool}", True)
    with pytest.raises(ValueError, match="takes no tools"):
        chat_prompt(Plain([]), [{"role": "user", "content": "Hi"}], tool)
    with pytest.raises(ValueError, match="takes no tools"):
        chat_prompt(Tok([]), [{"role": "user", "content": "Hi"}], tool)


def test_each_token_decodes_a_few_ids_not_the_whole_answer():
    """The whole answer was decoded again for every token, and searched for
    every stop string: a cost that grows with the square of its length, on
    every row of the batch, on the first stage (I12)."""
    class Counting(Tok):
        decoded = 0

        def decode(self, ids, skip_special_tokens=True):
            Counting.decoded += len(ids)
            return super().decode(ids, skip_special_tokens)

    pieces = [f"w{i % 97} " for i in range(2000)]
    s = TextStream(Counting(pieces), stop=["\nUser:"])
    out = [s.push(i) for i in range(len(pieces))] + [s.finish()]
    assert "".join(out) == "".join(pieces)
    assert Counting.decoded < 10 * len(pieces), Counting.decoded
