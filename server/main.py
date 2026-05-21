import asyncio
import json
import time
import uuid
from collections import deque
from fastapi import FastAPI, WebSocket, WebSocketDisconnect
from fastapi.middleware.cors import CORSMiddleware
from fastapi.staticfiles import StaticFiles
from fastapi.responses import FileResponse
from ai_handler import (
    interpret_task, analyze_reference_image,
    analyze_environment, analyze_live_frame,
    process_voice_update
)

app = FastAPI(title="Monitor AI")

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["*"],
    allow_headers=["*"],
)

analysis_log = deque(maxlen=1000)
sessions = {}


class Session:
    def __init__(self):
        self.id = str(uuid.uuid4())[:8]
        self.phase = "idle"           # idle → task_input → reference → env_check → monitoring
        self.task = ""
        self.task_config = {}
        self.frame_count = 0
        self.analysis_count = 0
        self.alert_count = 0
        self.last_analysis = 0
        self.interval = 4.0           # seconds between live analyses
        self.reference_image = None


@app.websocket("/ws")
async def ws_endpoint(websocket: WebSocket):
    await websocket.accept()
    session = Session()
    sessions[session.id] = session

    await send(websocket, {
        "type": "welcome",
        "phase": "idle",
        "message": "Monitor AI ready. Describe your task using voice or text to begin."
    })

    try:
        while True:
            raw = await websocket.receive_text()
            msg = json.loads(raw)
            await route(websocket, session, msg)
    except WebSocketDisconnect:
        sessions.pop(session.id, None)
    except Exception as e:
        sessions.pop(session.id, None)


async def route(ws: WebSocket, s: Session, msg: dict):
    t = msg.get("type")

    if t == "set_task":
        await handle_set_task(ws, s, msg)

    elif t == "voice_input":
        if s.phase == "monitoring":
            await handle_voice_update(ws, s, msg)
        else:
            await handle_set_task(ws, s, msg)

    elif t == "reference_image":
        await handle_reference_image(ws, s, msg)

    elif t == "env_check":
        await handle_env_check(ws, s, msg)

    elif t == "frame":
        if s.phase == "monitoring":
            await handle_live_frame(ws, s, msg)

    elif t == "start_monitoring":
        s.phase = "monitoring"
        await send(ws, {"type": "monitoring_started", "task": s.task, "message": "Monitoring started. Send camera frames."})

    elif t == "stop":
        s.phase = "idle"
        await send(ws, {"type": "stopped", "message": "Monitoring stopped."})

    elif t == "set_interval":
        s.interval = float(msg.get("value", 4.0))

    elif t == "ping":
        await send(ws, {"type": "pong"})


async def handle_set_task(ws: WebSocket, s: Session, msg: dict):
    task_text = msg.get("text", msg.get("task", ""))
    if not task_text:
        return

    await send(ws, {"type": "processing", "message": "Understanding your task..."})
    s.phase = "task_input"

    loop = asyncio.get_event_loop()
    result = await loop.run_in_executor(None, lambda: interpret_task(task_text))

    s.task = result.get("understood_task", task_text)
    s.task_config = {
        "task_type": result.get("task_type", "general"),
        "target_object": result.get("target_object", ""),
        "conditions": result.get("conditions", ""),
        "alert_on": result.get("alert_on", "anomalies")
    }
    s.phase = "reference"

    await send(ws, {
        "type": "task_understood",
        "phase": "reference",
        "task": s.task,
        "task_config": s.task_config,
        "reference_request": result.get("reference_image_request",
            f"Please show me a reference image or sample of: {s.task_config.get('target_object', 'the target')}"),
        "message": result.get("understood_task", s.task)
    })


async def handle_reference_image(ws: WebSocket, s: Session, msg: dict):
    image_b64 = msg.get("image", "")
    if not image_b64:
        return

    s.reference_image = image_b64
    await send(ws, {"type": "processing", "message": "Analyzing reference image..."})

    loop = asyncio.get_event_loop()
    result = await loop.run_in_executor(
        None, lambda: analyze_reference_image(image_b64, s.task)
    )

    if result.get("doable") and result.get("can_see_target"):
        s.phase = "env_check"
        await send(ws, {
            "type": "reference_ok",
            "phase": "env_check",
            **result,
            "next": "Now show me the camera view of the actual work area so I can verify the setup."
        })
    else:
        issues = result.get("issues", [])
        questions = result.get("clarification_questions", [])
        await send(ws, {
            "type": "reference_issue",
            "phase": "reference",
            **result,
            "message": result.get("summary", "I need a clearer reference image."),
            "retry": True
        })


async def handle_env_check(ws: WebSocket, s: Session, msg: dict):
    image_b64 = msg.get("image", "")
    if not image_b64:
        return

    await send(ws, {"type": "processing", "message": "Checking environment setup..."})

    loop = asyncio.get_event_loop()
    result = await loop.run_in_executor(
        None, lambda: analyze_environment(image_b64, s.task)
    )

    if result.get("ready"):
        s.phase = "ready"
        await send(ws, {
            "type": "env_ok",
            "phase": "ready",
            **result,
            "message": result.get("message", "Setup looks good! Ready to start monitoring."),
            "can_start": True
        })
    else:
        await send(ws, {
            "type": "env_issue",
            "phase": "env_check",
            **result,
            "message": result.get("placement_advice", "Please adjust the camera."),
            "retry": True
        })


async def handle_live_frame(ws: WebSocket, s: Session, msg: dict):
    s.frame_count += 1
    now = time.time()

    if now - s.last_analysis < s.interval:
        return

    s.last_analysis = now
    image_b64 = msg.get("frame", "")
    if not image_b64:
        return

    await send(ws, {"type": "analyzing"})

    loop = asyncio.get_event_loop()
    result = await loop.run_in_executor(
        None, lambda: analyze_live_frame(image_b64, s.task, s.task_config)
    )

    s.analysis_count += 1
    if result.get("status") in ("alert", "warning"):
        s.alert_count += 1

    result.update({
        "type": "analysis",
        "frame": s.frame_count,
        "analysis_num": s.analysis_count,
        "timestamp": time.time()
    })

    analysis_log.append({"session": s.id, **result})
    await send(ws, result)


async def handle_voice_update(ws: WebSocket, s: Session, msg: dict):
    text = msg.get("text", "")
    if not text:
        return

    await send(ws, {"type": "processing", "message": "Updating task..."})

    loop = asyncio.get_event_loop()
    result = await loop.run_in_executor(
        None, lambda: process_voice_update(text, s.task)
    )

    if result.get("changed"):
        s.task = result.get("new_task", s.task)
        s.task_config.update({
            "task_type": result.get("task_type", s.task_config.get("task_type")),
            "target_object": result.get("target_object", s.task_config.get("target_object")),
            "conditions": result.get("conditions", s.task_config.get("conditions")),
            "alert_on": result.get("alert_on", s.task_config.get("alert_on"))
        })

    result["type"] = "task_updated"
    await send(ws, result)


async def send(ws: WebSocket, data: dict):
    await ws.send_text(json.dumps(data))


@app.get("/api/status")
async def status():
    return {
        "online": True,
        "sessions": len(sessions),
        "total_analyses": len(analysis_log)
    }


@app.get("/api/log")
async def log():
    return {"entries": list(analysis_log)[-100:], "total": len(analysis_log)}
