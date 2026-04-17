import asyncio
import json
import os
import tempfile
from pathlib import Path
from typing import Dict, List, Optional

from fastapi import FastAPI, HTTPException, Request, status
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse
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
def delete_later(path: Path):
    try:
        path.unlink()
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
        return {"engine": engine, "voices": kokoro_voices}
    else:
        raise HTTPException(status_code=400, detail="Invalid engine")

@app.post("/synthesize")
async def synthesize(request: Request):
    data = await request.json()
    engine = data.get("engine")
    voice = data.get("voice")
    text = data.get("text", "")
    speed = data.get("speed", 1.0)

    if not engine or not voice:
        raise HTTPException(status_code=400, detail="Engine and voice are required")

    if not text.strip():
        raise HTTPException(status_code=400, detail="Text cannot be empty")

    # Split text into batches
    batches = []
    current_batch = []
    current_length = 0

    sentences = []
    buffer = []
    current_sentence_length = 0

    for char in text:
        buffer.append(char)
        current_sentence_length += 1
        if char in ".!?":
            # Look ahead to see if next char is capital or paragraph break
            next_char = text[text.index(char) + 1] if text.index(char) + 1 < len(text) else None
            if next_char and (next_char.isupper() or next_char in "\n\r"):
                sentence = "".join(buffer).strip()
                if sentence:
                    sentences.append(sentence)
                buffer = []
                current_sentence_length = 0

    # Add any remaining text
    if buffer:
        sentence = "".join(buffer).strip()
        if sentence:
            sentences.append(sentence)

    # Group sentences into batches
    for sentence in sentences:
        sentence_length = len(sentence)
        if current_length + sentence_length > 2500:
            if current_batch:
                batches.append({"text": " ".join(current_batch), "length": current_length})
                current_batch = []
                current_length = 0
        current_batch.append(sentence)
        current_length += sentence_length

    # Add final batch
    if current_batch:
        batches.append({"text": " ".join(current_batch), "length": current_length})

    # Merge last batch if under 500 chars
    if len(batches) > 1:
        last_batch = batches[-1]
        if last_batch["length"] < 500:
            second_last = batches[-2]
            merged_text = second_last["text"] + " " + last_batch["text"]
            merged_length = second_last["length"] + last_batch["length"] + 1
            batches = batches[:-2] + [{"text": merged_text, "length": merged_length}]

    # Process batches with concurrency limits
    results = []
    temp_files = []

    if engine == "edge_tts":
        semaphore = asyncio.Semaphore(3)  # 3 batches at a time
        async def process_edge_batch(batch_text):
            async with semaphore:
                try:
                    with tempfile.NamedTemporaryFile(suffix=".wav", delete=False) as tmp:
                        temp_path = Path(tmp.name)
                    await edge_tts.synthesize(
                        text=batch_text,
                        voice=voice,
                        speed=speed,
                        output_path=str(temp_path)
                    )
                    # Read audio data
                    data, samplerate = sf.read(temp_path)
                    return data, samplerate, temp_path
                except Exception as e:
                    print(f"Error processing Edge TTS batch: {e}")
                    return None, None, None

        tasks = []
        for batch in batches:
            tasks.append(process_edge_batch(batch["text"]))

        batch_results = await asyncio.gather(*tasks)
        for result in batch_results:
            data, samplerate, temp_path = result
            if data is not None:
                results.append((data, samplerate))
                temp_files.append(temp_path)

    elif engine == "kokoro":
        if not kokoro_loaded:
            raise HTTPException(status_code=503, detail="Kokoro engine is loading, please try again later")

        semaphore = asyncio.Semaphore(2)  # 2 batches at a time
        async def process_kokoro_batch(batch_text):
            async with semaphore:
                try:
                    with tempfile.NamedTemporaryFile(suffix=".wav", delete=False) as tmp:
                        temp_path = Path(tmp.name)
                    await kokoro.synthesize(
                        text=batch_text,
                        voice=voice,
                        speed=speed,
                        output_path=str(temp_path)
                    )
                    # Read audio data
                    data, samplerate = sf.read(temp_path)
                    return data, samplerate, temp_path
                except Exception as e:
                    print(f"Error processing Kokoro batch: {e}")
                    return None, None, None

        tasks = []
        for batch in batches:
            tasks.append(process_kokoro_batch(batch["text"]))

        batch_results = await asyncio.gather(*tasks)
        for result in batch_results:
            data, samplerate, temp_path = result
            if data is not None:
                results.append((data, samplerate))
                temp_files.append(temp_path)

    else:
        raise HTTPException(status_code=400, detail="Invalid engine")

    # Combine all results
    if results:
        combined_data = np.concatenate([data for data, _ in results])
        combined_samplerate = results[0][1] if results else 22050

        # Create temporary output file
        with tempfile.NamedTemporaryFile(suffix=".wav", delete=False) as tmp:
            output_path = Path(tmp.name)
        sf.write(output_path, combined_data, combined_samplerate)

        # Clean up temp files
        for temp_file in temp_files:
            delete_later(temp_file)

        return FileResponse(str(output_path), media_type="audio/wav", filename="output.wav")
    else:
        raise HTTPException(status_code=500, detail="Failed to synthesize audio")

if __name__ == "__main__":
    import uvicorn
    uvicorn.run(app, host="0.0.0.0", port=8080)