import asyncio
import json
import os
import tempfile
from pathlib import Path
from typing import Dict, List, Optional

from fastapi import FastAPI, HTTPException, Request, status
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse, HTMLResponse
import edge_tts
import kokoro
import soundfile as sf
import numpy as np

app = FastAPI()

# CORS middleware to allow frontend access
app.add_middleware(
    CORSMiddleware,
    allow_origins=["http://localhost:8000"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

@app.get("/", response_class=HTMLResponse)
async def serve_frontend():
    with open("index.html", "r", encoding="utf-8") as f:
        return f.read()

# Global state for Kokoro
kokoro_loaded = False
kokoro_lock = asyncio.Lock()
kokoro_voices = [
    {"id": "kokoro_16k", "name": "Kokoro 16kHz", "language": "eng", "gender": "neutral"},
    {"id": "kokoro_22k", "name": "Kokoro 22kHz", "language": "eng", "gender": "neutral"},
    {"id": "kokoro_24k", "name": "Kokoro 24kHz", "language": "eng", "gender": "neutral"},
]

# Load Kokoro in background
async def load_kokoro():
    global kokoro_pipeline, kokoro_ready
    try:
        from kokoro import KPipeline
        loop = asyncio.get_event_loop()
        kokoro_pipeline = await loop.run_in_executor(None, lambda: KPipeline(lang_code='a'))
        kokoro_ready = True
        print("Kokoro ready!")
    except Exception as e:
        print(f"Kokoro failed to load: {e}")

@app.on_event("startup")
async def startup_event():
    print("Kokoro loading...")
    asyncio.create_task(load_kokoro())

# Helper to parse Edge TTS voices
def parse_edge_voices() -> List[Dict[str, str]]:
    import subprocess
    result = subprocess.run(["edge-tts", "--list-voices"], capture_output=True, text=True)
    voices = []
    for line in result.stdout.strip().split("\n"):
        parts = line.strip().split()
        if parts and "-" in parts[0] and parts[0][0].isalpha():
            vid = parts[0]
            lang = "-".join(vid.split("-")[:2])
            gender = parts[1] if len(parts) > 1 else "Unknown"
            voices.append({"id": vid, "name": vid, "language": lang, "gender": gender})
    return voices

# Helper to delete temporary files
async def delete_later(path, delay=300):
    await asyncio.sleep(delay)
    try:
        if os.path.exists(path):
            os.remove(path)
    except Exception:
        pass

@app.get("/health")
async def health():
    return {"status": "ok", "kokoro_ready": kokoro_loaded}

@app.get("/voices/{engine}")
async def voices(engine: str):
    if engine == "edge_tts":
        try:
            voices = parse_edge_voices()
            return {"engine": engine, "voices": voices}
        except Exception as e:
            raise HTTPException(status_code=500, detail=f"Failed to get Edge TTS voices: {e}")
    elif engine == "kokoro":
        return [
            {"id": "af_heart", "name": "Heart (US Female)"},
            {"id": "af_bella", "name": "Bella (US Female)"},
            {"id": "af_nicole", "name": "Nicole (US Female)"},
            {"id": "af_sarah", "name": "Sarah (US Female)"},
            {"id": "am_adam", "name": "Adam (US Male)"},
            {"id": "am_michael", "name": "Michael (US Male)"},
            {"id": "bf_emma", "name": "Emma (UK Female)"},
            {"id": "bf_isabella", "name": "Isabella (UK Female)"},
            {"id": "bm_george", "name": "George (UK Male)"},
            {"id": "bm_lewis", "name": "Lewis (UK Male)"}
        ]
    else:
        raise HTTPException(status_code=400, detail="Invalid engine")

@app.post("/synthesize")
async def synthesize(request: Request):
    data = await request.json()
    engine = data.get("engine")
    voice = data.get("voice")
    text = data.get("text", "")
    speed = float(data.get("speed", 1.0))

    if not engine or not voice:
        raise HTTPException(status_code=400, detail="Engine and voice are required")
    if not text.strip():
        raise HTTPException(status_code=400, detail="Text cannot be empty")

    if engine == "edge_tts":
        try:
            rate_str = f"{int((speed - 1.0) * 100):+d}%"
            with tempfile.NamedTemporaryFile(suffix=".mp3", delete=False) as tmp:
                out = tmp.name
                communicate = edge_tts.Communicate(text=text, voice=voice, rate=rate_str)
                await communicate.save(out)
                asyncio.create_task(delete_later(out, 300))
                return FileResponse(out, media_type="audio/mpeg")
        except Exception as e:
            print(f"Edge TTS error: {e}")
            import traceback
            traceback.print_exc()
            raise HTTPException(status_code=500, detail=str(e))

    elif engine == "kokoro":
        if not kokoro_ready:
            raise HTTPException(status_code=503, detail="Kokoro still loading, please wait 30 seconds")
        try:
            with tempfile.NamedTemporaryFile(suffix=".wav", delete=False) as tmp:
                out = tmp.name
                def run():
                    chunks = list(kokoro_pipeline(text, voice=voice, speed=speed))
                    audio = np.concatenate([c for _, _, c in chunks])
                    sf.write(out, audio, 24000)
                await asyncio.get_event_loop().run_in_executor(None, run)
                asyncio.create_task(delete_later(out, 300))
                return FileResponse(out, media_type="audio/wav")
        except Exception as e:
            raise HTTPException(status_code=500, detail=str(e))

    else:
        raise HTTPException(status_code=400, detail="Invalid engine")

if __name__ == "__main__":
    import uvicorn
    uvicorn.run(app, host="0.0.0.0", port=8080)