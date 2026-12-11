"""
FastAPI server — entry point for the multimodal voice agent.

Serves the browser client and handles WebSocket connections
for real-time audio/video streaming.
"""

import asyncio
import json
from fastapi import FastAPI, WebSocket, WebSocketDisconnect
from fastapi.staticfiles import StaticFiles
from fastapi.responses import FileResponse
from pipeline.orchestrator import PipelineOrchestrator
from profiling.metrics import tracker
import config

app = FastAPI(title="Multimodal Voice Agent")
app.mount("/static", StaticFiles(directory="static"), name="static")


@app.get("/")
async def serve_client():
    return FileResponse("static/index.html")


@app.get("/health")
async def health_check():
    return {"status": "running", "profiling": tracker.summary()}


@app.websocket("/ws")
async def websocket_handler(ws: WebSocket):
    await ws.accept()
    print("[SERVER] client connected")

    orchestrator = PipelineOrchestrator(ws)
    await orchestrator.start()

    try:
        while True:
            message = await ws.receive()

            if message["type"] == "websocket.receive":
                if "bytes" in message and message["bytes"]:
                    raw = message["bytes"]

                    # first byte is a type flag from the client
                    # 0x01 = audio chunk, 0x02 = video frame
                    if len(raw) < 2:
                        continue

                    msg_type = raw[0]
                    payload = raw[1:]

                    if msg_type == 0x01:
                        await orchestrator.feed_audio(payload)
                    elif msg_type == 0x02:
                        await orchestrator.feed_video(payload)

                elif "text" in message and message["text"]:
                    data = json.loads(message["text"])
                    msg_kind = data.get("type") or data.get("command")

                    if msg_kind == "clear_history":
                        orchestrator.vlm.clear_history()
                        print("[SERVER] conversation history cleared")

                    elif msg_kind == "barge_in":
                        print("[BARGE-IN] client triggered interruption")
                        await orchestrator.handle_barge_in()

                    elif msg_kind == "playback_done":
                        orchestrator.handle_playback_done()

    except WebSocketDisconnect:
        print("[SERVER] client disconnected")
    except Exception as e:
        print(f"[SERVER] error: {e}")
    finally:
        await orchestrator.stop()


if __name__ == "__main__":
    import uvicorn
    uvicorn.run(
        "main:app",
        host=config.HOST,
        port=config.PORT,
        log_level="info"
    )