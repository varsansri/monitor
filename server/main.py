import asyncio
import json
import time
import uuid
from collections import deque
from fastapi import FastAPI, WebSocket, WebSocketDisconnect
from fastapi.middleware.cors import CORSMiddleware
from ai_handler import interpret_task, analyze_reference_image, analyze_environment, analyze_live_frame, process_voice_update
from chunk_processor import setup_session, process_chunk, finalize_recording, CHUNK_SIZE

app = FastAPI(title="Monitor AI")
app.add_middleware(CORSMiddleware, allow_origins=["*"], allow_methods=["*"], allow_headers=["*"])

sessions = {}
analysis_log = deque(maxlen=1000)


class Session:
    def __init__(self):
        self.id = str(uuid.uuid4())[:8]
        self.phase = "idle"
        self.task = ""
        self.task_config = {}
        self.recording = None          # RecordingSession when recording
        self.live_interval = 4.0
        self.last_live_analysis = 0
        self.frame_count = 0


@app.websocket("/ws")
async def ws_endpoint(websocket: WebSocket):
    await websocket.accept()
    s = Session()
    sessions[s.id] = s
    loop = asyncio.get_event_loop()

    await send(websocket, {
        "type": "welcome", "phase": "idle",
        "message": "Monitor AI ready. Describe your task to begin."
    })

    try:
        while True:
            raw = await websocket.receive_text()
            msg = json.loads(raw)
            await route(websocket, s, msg, loop)
    except WebSocketDisconnect:
        sessions.pop(s.id, None)
    except Exception:
        sessions.pop(s.id, None)


async def route(ws, s, msg, loop):
    t = msg.get("type")

    if t in ("set_task", "voice_input") and s.phase not in ("monitoring", "recording"):
        await handle_set_task(ws, s, msg, loop)

    elif t == "voice_input" and s.phase == "monitoring":
        await handle_voice_update(ws, s, msg, loop)

    elif t == "voice_input" and s.phase == "recording":
        # Allow updating task while recording
        text = msg.get("text", "")
        await send(ws, {"type": "info", "message": f"Recording in progress. Current count: {s.recording.total_events if s.recording else 0}"})

    elif t == "reference_image":
        await handle_reference_image(ws, s, msg, loop)

    elif t == "env_check":
        await handle_env_check(ws, s, msg, loop)

    elif t == "start_monitoring":
        s.phase = "monitoring"
        await send(ws, {"type": "monitoring_started", "task": s.task})

    elif t == "frame":
        if s.phase == "monitoring":
            await handle_live_frame(ws, s, msg, loop)
        elif s.phase == "recording":
            await handle_recording_frame(ws, s, msg, loop)

    elif t == "start_recording":
        await handle_start_recording(ws, s, loop)

    elif t == "stop_recording":
        await handle_stop_recording(ws, s, loop)

    elif t == "stop":
        s.phase = "idle"
        await send(ws, {"type": "stopped"})

    elif t == "set_interval":
        s.live_interval = float(msg.get("value", 4.0))

    elif t == "ping":
        await send(ws, {"type": "pong"})


# ── ONBOARDING ───────────────────────────────────────────────────────────────

async def handle_set_task(ws, s, msg, loop):
    text = msg.get("text", msg.get("task", ""))
    if not text:
        return
    await send(ws, {"type": "processing", "message": "Understanding your task..."})
    s.phase = "task_input"

    result = await loop.run_in_executor(None, lambda: interpret_task(text))
    s.task = result.get("understood_task", text)
    s.task_config = {
        "task_type": result.get("task_type", "general"),
        "target_object": result.get("target_object", ""),
        "conditions": result.get("conditions", ""),
        "alert_on": result.get("alert_on", "anomalies")
    }
    s.phase = "reference"
    await send(ws, {
        "type": "task_understood", "phase": "reference",
        "task": s.task, "task_config": s.task_config,
        "reference_request": result.get("reference_image_request",
            f"Show me a sample image of: {s.task_config.get('target_object', 'the target')}"),
    })


async def handle_reference_image(ws, s, msg, loop):
    b64 = msg.get("image", "")
    if not b64:
        return
    await send(ws, {"type": "processing", "message": "Analyzing reference image..."})
    result = await loop.run_in_executor(None, lambda: analyze_reference_image(b64, s.task))

    if result.get("doable") and result.get("can_see_target"):
        s.phase = "env_check"
        await send(ws, {"type": "reference_ok", "phase": "env_check", **result,
                        "next": "Now show me the camera view of the work area."})
    else:
        await send(ws, {"type": "reference_issue", "phase": "reference", **result, "retry": True})


async def handle_env_check(ws, s, msg, loop):
    b64 = msg.get("image", "")
    if not b64:
        return
    await send(ws, {"type": "processing", "message": "Checking environment setup..."})
    result = await loop.run_in_executor(None, lambda: analyze_environment(b64, s.task))

    if result.get("ready"):
        s.phase = "ready"
        await send(ws, {"type": "env_ok", "phase": "ready", **result, "can_start": True})
    else:
        await send(ws, {"type": "env_issue", "phase": "env_check", **result, "retry": True})


# ── RECORDING MODE ────────────────────────────────────────────────────────────

async def handle_start_recording(ws, s, loop):
    s.recording = await setup_session(s.task, lambda d: send(ws, d))
    s.phase = "recording"
    await send(ws, {
        "type": "recording_started",
        "task": s.task,
        "message": "Recording started. Perform the action in front of the camera."
    })


async def handle_recording_frame(ws, s, msg, loop):
    if not s.recording or not s.recording.active:
        return

    b64 = msg.get("frame", "")
    if not b64:
        return

    s.recording.frame_buffer.append(b64)
    s.recording.total_frames += 1

    if len(s.recording.frame_buffer) >= CHUNK_SIZE:
        ok = await process_chunk(s.recording, lambda d: send(ws, d), loop)
        if not ok:
            s.recording.active = False
            s.phase = "ready"


async def handle_stop_recording(ws, s, loop):
    if not s.recording:
        await send(ws, {"type": "error", "message": "No active recording."})
        return

    s.recording.active = False
    report = await finalize_recording(s.recording, lambda d: send(ws, d), loop)
    s.phase = "ready"
    s.recording = None
    await send(ws, report)


# ── LIVE MONITORING ────────────────────────────────────────────────────────────

async def handle_live_frame(ws, s, msg, loop):
    s.frame_count += 1
    now = time.time()
    if now - s.last_live_analysis < s.live_interval:
        return
    s.last_live_analysis = now
    b64 = msg.get("frame", "")
    if not b64:
        return

    await send(ws, {"type": "analyzing"})
    result = await loop.run_in_executor(
        None, lambda: analyze_live_frame(b64, s.task, s.task_config)
    )
    result.update({"type": "analysis", "frame": s.frame_count, "timestamp": time.time()})
    analysis_log.append({"session": s.id, **result})
    await send(ws, result)


async def handle_voice_update(ws, s, msg, loop):
    text = msg.get("text", "")
    if not text:
        return
    await send(ws, {"type": "processing", "message": "Updating task..."})
    result = await loop.run_in_executor(None, lambda: process_voice_update(text, s.task))
    if result.get("changed"):
        s.task = result.get("new_task", s.task)
    result["type"] = "task_updated"
    await send(ws, result)


async def send(ws, data):
    await ws.send_text(json.dumps(data))


@app.get("/api/status")
async def status():
    return {"online": True, "sessions": len(sessions)}
