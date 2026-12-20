"""Speech helpers: transcription through an OpenAI-compatible API, optional edge-tts."""
import httpx

HINGLISH_HINT = "Hinglish: mera order kahan hai, return karna hai, refund kab milega, coupon lagao"


class SpeechError(RuntimeError):
    pass


class Transcriber:
    def __init__(self, base_url, api_key, model, language="hi", prompt=HINGLISH_HINT,
                 timeout=60.0, client=None):
        self.url = base_url.rstrip("/") + "/audio/transcriptions"
        self.headers = {"Authorization": f"Bearer {api_key}"} if api_key else {}
        self.model, self.language, self.prompt = model, language, prompt
        self.client = client or httpx.Client(timeout=timeout)

    def transcribe(self, audio, filename="audio.webm", content_type="audio/webm"):
        data = {"model": self.model, "response_format": "json", "temperature": "0"}
        if self.language:
            data["language"] = self.language
        if self.prompt:
            data["prompt"] = self.prompt
        try:
            response = self.client.post(self.url, headers=self.headers, data=data,
                                        files={"file": (filename, audio, content_type)})
        except httpx.HTTPError as error:
            raise SpeechError(f"network error: {error.__class__.__name__}") from error
        if response.status_code != 200:
            raise SpeechError(f"transcription failed: HTTP {response.status_code}")
        try:
            return response.json()["text"].strip()
        except (KeyError, ValueError, AttributeError) as error:
            raise SpeechError("unexpected transcription response") from error


async def synthesize_edge(text, voice):
    """Return MP3 bytes using the optional edge-tts package."""
    try:
        import edge_tts
    except ImportError as error:
        raise SpeechError("edge-tts is not installed (pip install edge-tts)") from error
    chunks = []
    async for item in edge_tts.Communicate(text, voice).stream():
        if item["type"] == "audio":
            chunks.append(item["data"])
    if not chunks:
        raise SpeechError("no audio produced")
    return b"".join(chunks)
