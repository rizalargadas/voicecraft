# VoiceCraft — Simple TTS App

## What This Is
A simple text-to-speech app. Two engines: Edge TTS and Kokoro TTS.
Frontend: index.html. Backend: server.py. Run server first, then open index.html.

## How to Run
1. Activate venv: tts-env\Scripts\activate
2. python server.py
3. Open http://localhost:8080 in Chrome

## File Structure
index.html   — entire frontend (HTML + CSS + JS in one file)
server.py    — FastAPI backend (~80 lines)
start.bat    — double-click to start server on Windows

## Engines
- edge_tts: Microsoft neural voices, needs internet, fast (2-5s/batch)
- kokoro: offline neural voices, loads on startup (~30s), 5-15s/batch

## API Endpoints
GET  /health              → {"status":"ok","kokoro_ready":true/false}
GET  /voices/{engine}     → list of voices
POST /synthesize          → {engine, voice, text, speed} → audio file

## Text Splitting
- Split at sentence endings (. ! ?) before a capital letter or paragraph break
- Target 2500 chars per batch, never cut mid-sentence
- Merge trailing batch under 500 chars into previous

## Voice Preview Phrase
"She was shocked when she opened the door, 'What the hell are you doing here, Kyle? I'm gonna fucking kill you!'"

## Concurrency
- edge_tts: 3 batches at a time
- kokoro: 2 batches at a time

## Code Rules
- No JS frameworks, no CSS frameworks — vanilla only
- All JS in one <script> tag at bottom of index.html
- All CSS in one <style> tag in index.html head
- Keep functions short and commented
- async/await for all fetch calls

## Python Environment
- Use Python 3.11 venv located at tts-env\
- Always activate before running: tts-env\Scripts\activate
- Install command: pip install fastapi uvicorn edge-tts kokoro soundfile numpy --only-binary=:all:

## Git Rules
- Branch per feature, never commit to main directly