"""
Universal chunk-based video processor.
Manages recording sessions, strategy switching, auto-tuning, and reporting.
"""
import time
import asyncio
from collections import deque
from dataclasses import dataclass, field
from typing import Optional, Callable

from vision_engine import (
    TrackingState, StrategySpec, decode_frame, process_frame,
    is_struggling, chunk_summary, auto_tune
)
from strategy_engine import (
    generate_strategies, spec_from_dict, ask_when_stuck, compile_report
)

CHUNK_SIZE = 18           # frames per chunk
MAX_STRUGGLE_CHUNKS = 2   # switch strategy after this many struggling chunks
CALIBRATION_FRAMES = 15   # frames to collect before counting starts


@dataclass
class RecordingSession:
    task: str
    strategy_plan: dict = field(default_factory=dict)
    strategy_dicts: list = field(default_factory=list)    # raw dicts from Claude
    current_idx: int = 0
    spec: Optional[StrategySpec] = None
    state: Optional[TrackingState] = None
    frame_buffer: list = field(default_factory=list)
    chunk_log: list = field(default_factory=list)
    keyframes: deque = field(default_factory=lambda: deque(maxlen=6))
    total_frames: int = 0
    struggle_chunks: int = 0
    start_time: float = field(default_factory=time.time)
    strategies_used: list = field(default_factory=list)
    active: bool = False
    chunk_start_events: int = 0   # event count at start of current chunk

    @property
    def total_events(self) -> int:
        return self.state.event_count if self.state else 0

    @property
    def duration(self) -> float:
        return time.time() - self.start_time

    def load_strategy(self, idx: int):
        if idx >= len(self.strategy_dicts):
            return False
        direction = self.strategy_plan.get("motion_direction", "any")
        self.spec = spec_from_dict(self.strategy_dicts[idx], direction)
        self.state = TrackingState()
        self.current_idx = idx
        if self.spec.name not in self.strategies_used:
            self.strategies_used.append(self.spec.name)
        return True

    def next_strategy(self) -> bool:
        return self.load_strategy(self.current_idx + 1)


# ── SESSION SETUP ──────────────────────────────────────────────────────────────

async def setup_session(task: str, send_fn: Callable) -> RecordingSession:
    await send_fn({"type": "generating_strategies",
                   "message": "Thinking about how to detect this..."})

    loop = asyncio.get_event_loop()
    plan = await loop.run_in_executor(None, lambda: generate_strategies(task))

    session = RecordingSession(task=task)
    session.strategy_plan = plan
    session.strategy_dicts = plan.get("strategies", [])
    session.active = True
    session.load_strategy(0)

    names = [s.get("name","?") for s in session.strategy_dicts]
    await send_fn({
        "type": "strategies_ready",
        "proxy_signal": plan.get("proxy_signal", "movement"),
        "what_counts": plan.get("what_counts_as_event", "each motion event"),
        "setup_instructions": plan.get("setup_instructions", "Position camera clearly."),
        "why_proxy": plan.get("why_proxy", ""),
        "event_description": plan.get("event_description", ""),
        "strategies": names,
        "current_strategy": names[0] if names else "motion tracker",
        "detection_type": session.spec.detection_type if session.spec else "motion_sweep",
    })
    return session


# ── CHUNK PROCESSING ──────────────────────────────────────────────────────────

async def process_chunk(session: RecordingSession, send_fn: Callable, loop) -> bool:
    if not session.frame_buffer or not session.spec or not session.state:
        return True

    chunk_num = len(session.chunk_log) + 1
    session.chunk_start_events = session.total_events

    for b64 in session.frame_buffer:
        frame = decode_frame(b64)
        if frame is None:
            continue
        # Skip counting during calibration
        if session.state.total_frames < CALIBRATION_FRAMES:
            process_frame(frame, session.state, session.spec)
        else:
            process_frame(frame, session.state, session.spec)

    # Save keyframe from middle of chunk
    mid = len(session.frame_buffer) // 2
    if session.frame_buffer:
        session.keyframes.append(session.frame_buffer[mid])

    # Auto-tune sensitivity if struggling
    tune_msg = auto_tune(session.state, session.spec)

    summary = chunk_summary(session.state, session.chunk_start_events)
    summary.update({
        "chunk": chunk_num,
        "strategy": session.spec.name,
        "detection_type": session.spec.detection_type,
        "tune_msg": tune_msg,
    })
    session.chunk_log.append(summary)
    session.frame_buffer = []

    events_this_chunk = summary["events_in_chunk"]
    struggling = summary["struggling"]

    # Build live message
    msg_parts = []
    if events_this_chunk > 0:
        msg_parts.append(f"⚡ +{events_this_chunk} event{'s' if events_this_chunk>1 else ''}")
    msg_parts.append(f"Total: {session.total_events}")
    if tune_msg:
        msg_parts.append(f"(adjusted: {tune_msg})")

    await send_fn({
        "type": "chunk_result",
        "chunk": chunk_num,
        "events_this_chunk": events_this_chunk,
        "total_events": session.total_events,
        "strategy": session.spec.name,
        "detection_type": session.spec.detection_type,
        "motion_ratio": summary["motion_ratio"],
        "sensitivity": summary["sensitivity"],
        "struggling": struggling,
        "duration": round(session.duration, 1),
        "message": " · ".join(msg_parts),
        "tune_msg": tune_msg,
    })

    # Handle struggling
    if struggling:
        session.struggle_chunks += 1

        if session.struggle_chunks >= MAX_STRUGGLE_CHUNKS:
            if session.next_strategy():
                session.struggle_chunks = 0
                await send_fn({
                    "type": "strategy_switch",
                    "strategy": session.spec.name,
                    "detection_type": session.spec.detection_type,
                    "message": f"Trying different approach → {session.spec.name} ({session.spec.detection_type})"
                })
            else:
                # All strategies exhausted — ask Claude
                await send_fn({"type": "asking_claude",
                               "message": "All approaches tried. Consulting AI..."})
                kf = list(session.keyframes)
                mr = summary["motion_ratio"]
                guidance = await loop.run_in_executor(
                    None,
                    lambda: ask_when_stuck(kf, session.task, session.spec.name,
                                          chunk_num, session.total_events, mr)
                )

                if guidance.get("action") == "error":
                    await send_fn({
                        "type": "detection_issue",
                        "message": guidance.get("message", "Cannot detect events."),
                        "user_instruction": guidance.get("user_instruction", "Adjust camera."),
                        "total_events": session.total_events,
                        "problem": guidance.get("problem", "")
                    })
                    return False

                # Inject Claude's suggested strategy and switch to it
                new_s = guidance.get("new_strategy", {})
                new_s["name"] = f"ai_suggested_{new_s.get('detection_type','motion_burst')}"
                new_s.setdefault("reference_position", 0.5)
                new_s.setdefault("min_displacement", 0.08)
                new_s.setdefault("sensitivity", 0.85)
                new_s.setdefault("min_object_size", 0.01)
                new_s.setdefault("cycle_axis", "y")
                new_s.setdefault("burst_threshold", 0.015)
                session.strategy_dicts.append(new_s)
                session.next_strategy()
                session.struggle_chunks = 0

                await send_fn({
                    "type": "strategy_switch",
                    "strategy": session.spec.name,
                    "detection_type": session.spec.detection_type,
                    "message": guidance.get("message", "Trying AI-suggested approach..."),
                    "user_instruction": guidance.get("user_instruction", ""),
                    "problem": guidance.get("problem", "")
                })
    else:
        session.struggle_chunks = max(0, session.struggle_chunks - 1)

    return True


# ── FINALIZE ─────────────────────────────────────────────────────────────────

async def finalize_recording(session: RecordingSession, send_fn: Callable, loop) -> dict:
    if session.frame_buffer:
        await process_chunk(session, send_fn, loop)

    await send_fn({
        "type": "compiling_report",
        "message": f"Compiling report — {session.total_events} events detected over {session.duration:.0f}s..."
    })

    last_kf = list(session.keyframes)[-1] if session.keyframes else None
    report = await loop.run_in_executor(
        None,
        lambda: compile_report(
            session.task, session.total_events, session.chunk_log,
            session.strategies_used, session.duration, last_kf
        )
    )

    report.update({
        "type": "final_report",
        "duration": round(session.duration, 1),
        "chunks_processed": len(session.chunk_log),
        "strategies_used": session.strategies_used,
    })
    return report
