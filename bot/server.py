"""FastAPI app: chat and voice endpoints plus the web UI."""
import re
from collections import OrderedDict
from pathlib import Path

from fastapi import FastAPI, File, Form, HTTPException, UploadFile
from fastapi.responses import FileResponse, Response
from pydantic import BaseModel, Field

from bot.agent import Session
from bot.speech import SpeechError, synthesize_edge

STATIC = Path(__file__).parent / "static"
SESSION_ID = re.compile(r"^[A-Za-z0-9_-]{8,64}$")
MAX_AUDIO_BYTES = 5 * 1024 * 1024


class ChatIn(BaseModel):
    session_id: str
    message: str = Field(min_length=1, max_length=500)


class TTSIn(BaseModel):
    text: str = Field(min_length=1, max_length=600)


def create_app(agent, transcriber=None, tts_provider="browser", tts_voice="hi-IN-SwaraNeural",
               max_sessions=500, debug=False):
    app = FastAPI(title="Hinglish support bot")
    sessions = OrderedDict()

    def session_for(session_id):
        if not SESSION_ID.match(session_id):
            raise HTTPException(422, "invalid session id")
        if session_id not in sessions:
            sessions[session_id] = Session()
            while len(sessions) > max_sessions:
                sessions.popitem(last=False)
        sessions.move_to_end(session_id)
        return sessions[session_id]

    def answer(session_id, text):
        result = agent.turn(session_for(session_id), text)
        body = {"reply": result["reply"], "action": result["action"], "tool": result["tool"]}
        if debug:
            body["trace"] = result["trace"]
        return body

    @app.get("/api/config")
    def config():
        return {"voice_input": transcriber is not None, "tts": tts_provider}

    @app.post("/api/chat")
    def chat(payload: ChatIn):
        return answer(payload.session_id, payload.message)

    @app.post("/api/voice")
    def voice(session_id: str = Form(...), audio: UploadFile = File(...)):
        if transcriber is None:
            raise HTTPException(501, "voice input is not configured (set STT_MODEL)")
        data = audio.file.read(MAX_AUDIO_BYTES + 1)
        if not data or len(data) > MAX_AUDIO_BYTES:
            raise HTTPException(413 if data else 422, "audio is empty or larger than 5 MB")
        try:
            transcript = transcriber.transcribe(data, audio.filename or "audio.webm",
                                                audio.content_type or "audio/webm")
        except SpeechError as error:
            raise HTTPException(502, str(error)) from error
        if not transcript:
            raise HTTPException(422, "no speech detected")
        return {"transcript": transcript, **answer(session_id, transcript[:500])}

    @app.post("/api/tts")
    async def tts(payload: TTSIn):
        if tts_provider != "edge":
            raise HTTPException(501, "server-side speech is not enabled (TTS_PROVIDER=edge)")
        try:
            audio = await synthesize_edge(payload.text, tts_voice)
        except SpeechError as error:
            raise HTTPException(502, str(error)) from error
        return Response(audio, media_type="audio/mpeg")

    @app.get("/")
    def index():
        return FileResponse(STATIC / "index.html")

    return app
