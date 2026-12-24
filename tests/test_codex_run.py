import json

import pytest

from pact import codex_run as C

DONE = {"type": "turn.completed", "usage": {"input_tokens": 1, "output_tokens": 1}}
MSG = {"type": "item.completed", "item": {"type": "agent_message", "text": '{"ok": true}'}}
item = lambda **k: {"type": "item.completed", "item": k}
stream = lambda *e: "\n".join(map(json.dumps, e))


def test_plain_answer_and_the_expected_notice_are_accepted():
    note = item(type="error", severity="warning", message=C.NO_CODE_MODE + " more")
    assert C.parse(stream({"type": "thread.started"}, note, MSG, DONE))[0] == {"ok": True}


@pytest.mark.parametrize("bad", [item(type="command_execution", command="ls"), item(type="mcp_tool_call"), item(type="web_search"),
                                 item(type="error", severity="error", message="x"), item(type="error", severity="warning", message="other")])
def test_any_action_or_other_error_is_rejected(bad):
    with pytest.raises(RuntimeError):
        C.parse(stream(bad, MSG, DONE))


def test_quota_and_incomplete_streams():
    with pytest.raises(C.Quota):
        C.parse(stream({"type": "error", "message": "You've hit your usage limit"}))
    with pytest.raises(RuntimeError):
        C.parse(stream(MSG))
