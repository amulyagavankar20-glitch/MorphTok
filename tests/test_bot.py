import json

import httpx
import pytest
from fastapi.testclient import TestClient

from bot.agent import HANDOFF, OUTAGE, REFUSAL, Agent, Session, yes_no
from bot.backend import MockBackend
from bot.config import ConfigError, Settings
from bot.llm import LLMClient, LLMError
from bot.server import create_app
from bot.speech import SpeechError, Transcriber


class FakeLLM:
    """Returns scripted replies in order; records every call."""

    def __init__(self, *replies):
        self.replies, self.calls = list(replies), []

    def chat(self, messages, **kwargs):
        self.calls.append(messages)
        reply = self.replies.pop(0) if self.replies else ""
        if isinstance(reply, Exception):
            raise reply
        return reply


def call(tool, **args):
    return json.dumps({"action": "tool_call", "tool": tool, "args": args})


def make(*replies):
    llm = FakeLLM(*replies)
    return Agent(llm, MockBackend()), llm


def test_tool_call_runs_backend_and_uses_composed_reply():
    agent, llm = make(call("track_order", order_id="ord123456"), "Aapka order raste me hai.")
    result = agent.turn(Session(), "mera ord123456 kahan hai")
    assert result["action"] == "tool_call" and result["tool"] == "track_order"
    assert result["reply"] == "Aapka order raste me hai."
    assert result["trace"]["facts"]["order_id"] == "ord123456"
    assert "Facts:" in llm.calls[-1][-1]["content"]


def test_template_reply_when_compose_fails():
    agent, _ = make(call("check_stock", product="power_bank"), LLMError("down"))
    reply = agent.turn(Session(), "power bank hai?")["reply"]
    assert "power bank" in reply


def test_invalid_output_gets_one_corrective_retry_then_handoff():
    agent, llm = make("sorry no json", call("track_order", order_id="bad"))
    result = agent.turn(Session(), "x")
    assert result["reply"] == HANDOFF and result["action"] == "handoff"
    assert len(llm.calls) == 2 and "invalid" in llm.calls[1][-1]["content"]
    agent, _ = make("garbage", call("track_order", order_id="ord000001"), "ok")
    assert agent.turn(Session(), "x")["action"] == "tool_call"


def test_refuse_and_clarify_and_outage():
    agent, _ = make('{"action":"refuse"}')
    assert agent.turn(Session(), "joke suna")["reply"] == REFUSAL
    agent, _ = make('{"action":"clarify","tool":"track_order","missing":["order_id"]}')
    reply = agent.turn(Session(), "order kahan hai")
    assert reply["action"] == "clarify" and "order ID" in reply["reply"]
    agent, _ = make(LLMError("boom"))
    assert agent.turn(Session(), "x")["reply"] == OUTAGE


def test_destructive_tools_need_confirmation():
    agent, _ = make(call("cancel_order", order_id="ord123456"), "Cancel karun? haan likhein.",
                    "Order cancel ho gaya.")
    session = Session()
    first = agent.turn(session, "ord123456 cancel karo")
    assert first["action"] == "confirm" and session.pending
    done = agent.turn(session, "haan kar do")
    assert done["action"] == "tool_call" and done["trace"]["facts"]["cancelled"] is True
    assert session.pending is None

    agent, _ = make(call("start_return", order_id="ord123456", reason="size"), "Confirm?")
    session = Session()
    agent.turn(session, "return karna hai")
    declined = agent.turn(session, "nahi rehne do")
    assert declined["action"] == "declined" and session.pending is None


def test_history_is_sent_and_capped():
    agent, llm = make(*(['{"action":"refuse"}'] * 10))
    session = Session()
    for index in range(10):
        agent.turn(session, f"msg {index}")
    assert len(session.history) <= 2 * agent.max_history
    sent = [m["content"] for m in llm.calls[-1]]
    assert "msg 8" in sent and "msg 9" in sent


def test_yes_no_detection():
    assert yes_no("haan kar do") is True and yes_no("Yes") is True
    assert yes_no("nahi karo") is False and yes_no("mat karo") is False
    assert yes_no("mera order kahan hai") is None


def test_settings_require_the_llm_variables():
    with pytest.raises(ConfigError):
        Settings.from_env({})
    env = {"LLM_BASE_URL": "https://x/v1/", "LLM_API_KEY": "k", "LLM_MODEL": "m"}
    settings = Settings.from_env(env)
    assert settings.llm_base_url == "https://x/v1" and settings.stt_model == "" and settings.tts_provider == "browser"


def mock_client(handler):
    return httpx.Client(transport=httpx.MockTransport(handler))


def test_llm_client_retries_then_returns_content():
    seen = []

    def handler(request):
        seen.append(json.loads(request.content))
        if len(seen) == 1:
            return httpx.Response(429)
        return httpx.Response(200, json={"choices": [{"message": {"content": "hi"}}]})

    llm = LLMClient("https://x/v1", "key", "m", client=mock_client(handler), sleep=lambda _: None)
    assert llm.chat([{"role": "user", "content": "a"}]) == "hi" and len(seen) == 2
    assert seen[0]["model"] == "m"


def test_llm_client_fails_cleanly():
    llm = LLMClient("https://x/v1", "key", "m", retries=1, sleep=lambda _: None,
                    client=mock_client(lambda r: httpx.Response(401)))
    with pytest.raises(LLMError):
        llm.chat([])
    llm = LLMClient("https://x/v1", "key", "m", retries=1, sleep=lambda _: None,
                    client=mock_client(lambda r: httpx.Response(503)))
    with pytest.raises(LLMError):
        llm.chat([])
    llm = LLMClient("https://x/v1", "key", "m", client=mock_client(lambda r: httpx.Response(200, json={})))
    with pytest.raises(LLMError):
        llm.chat([])


def test_transcriber_posts_audio_and_parses_text():
    def handler(request):
        assert request.url.path.endswith("/audio/transcriptions")
        assert b"whisper-x" in request.content and b"hi" in request.content
        return httpx.Response(200, json={"text": " mera order kahan hai "})

    transcriber = Transcriber("https://x/v1", "k", "whisper-x", client=mock_client(handler))
    assert transcriber.transcribe(b"audio") == "mera order kahan hai"
    bad = Transcriber("https://x/v1", "k", "w", client=mock_client(lambda r: httpx.Response(500)))
    with pytest.raises(SpeechError):
        bad.transcribe(b"audio")


SID = "abcdef1234567890"


def server(*replies, transcriber=None, tts="browser"):
    agent, _ = make(*replies)
    return TestClient(create_app(agent, transcriber, tts))


def test_server_chat_config_and_validation():
    client = server('{"action":"refuse"}')
    assert client.get("/").status_code == 200 and "Hinglish" in client.get("/").text
    assert client.get("/api/config").json() == {"voice_input": False, "tts": "browser"}
    ok = client.post("/api/chat", json={"session_id": SID, "message": "joke suna"})
    assert ok.json() == {"reply": REFUSAL, "action": "refuse", "tool": None}
    assert client.post("/api/chat", json={"session_id": "x", "message": "hi"}).status_code == 422
    assert client.post("/api/chat", json={"session_id": SID, "message": ""}).status_code == 422
    assert client.post("/api/chat", json={"session_id": SID, "message": "a" * 501}).status_code == 422


def test_server_voice_flow_and_errors():
    transcriber = Transcriber("https://x/v1", "k", "w", client=mock_client(
        lambda r: httpx.Response(200, json={"text": "joke suna"})))
    client = server('{"action":"refuse"}', transcriber=transcriber)
    response = client.post("/api/voice", data={"session_id": SID},
                           files={"audio": ("a.webm", b"x" * 2000, "audio/webm")})
    body = response.json()
    assert response.status_code == 200 and body["transcript"] == "joke suna" and body["reply"] == REFUSAL
    assert client.post("/api/voice", data={"session_id": SID},
                       files={"audio": ("a.webm", b"", "audio/webm")}).status_code == 422
    no_voice = server()
    assert no_voice.post("/api/voice", data={"session_id": SID},
                         files={"audio": ("a.webm", b"x", "audio/webm")}).status_code == 501
    assert no_voice.post("/api/tts", json={"text": "hi"}).status_code == 501


def test_sessions_are_isolated_and_bounded():
    agent, _ = make(call("cancel_order", order_id="ord123456"), "Confirm?", '{"action":"refuse"}')
    client = TestClient(create_app(agent, max_sessions=2))
    client.post("/api/chat", json={"session_id": SID, "message": "cancel ord123456"})
    other = client.post("/api/chat", json={"session_id": "zzzzzzzz9999", "message": "haan"})
    assert other.json()["action"] == "refuse"  # no pending call leaks across sessions
