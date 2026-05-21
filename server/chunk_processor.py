"""
Chunk-based video processor.
Collects frames into chunks, runs OpenCV strategies, manages strategy switching.
"""
import time
import asyncio
from collections import deque
from dataclasses import dataclass, field
from typing import Optional, Callable
from vision_engine import (
    StrategyConfig, TrackingState, decode_frame,
    process_frame, is_struggling, get_chunk_summary
)
from strategy_engine import generate_strategies, ask_claude_when_stuck, compile_final_report


CHUNK_SIZE = 20          # frames per chunk (~2-3 sec at ~8fps from browser)
MAX_STRUGGLE_CHUNKS = 2  # switch strategy after this many struggling chunks


@dataclass
class RecordingSession:
    task: str
    strategy_plan: dict = field(default_factory=dict)
    strategies: list = field(default_factory=list)
    current_strategy_idx: int = 0
    tracking_state: Optional[TrackingState] = None
    frame_buffer: list = field(default_factory=list)
    chunk_log: list = field(default_factory=list)
    keyframes: deque = field(default_factory=lambda: deque(maxlen=5))
    total_frames: int = 0
    total_events: int = 0
    struggle_chunks: int = 0
    start_time: float = field(default_factory=time.time)
    strategies_used: list = field(default_factory=list)
    active: bool = False
    chunk_events: int = 0  # events in current chunk

    @property
    def current_strategy(self) -> Optional[StrategyConfig]:
        if not self.strategies or self.current_strategy_idx >= len(self.strategies):
            return None
        s = self.strategies[self.current_strategy_idx]
        return StrategyConfig(
            name=s.get("name", f"strategy_{self.current_strategy_idx}"),
            method=s.get("method", "motion_centroid"),
            direction=self.strategy_plan.get("direction", "any"),
            reference_ratio=s.get("reference_ratio", 0.5),
            min_displacement=s.get("min_displacement", 0.15),
        )

    @property
    def duration(self) -> float:
        return time.time() - self.start_time


async def setup_session(task: str, send_fn: Callable) -> RecordingSession:
    """Generate strategies for the task via Claude, set up session."""
    await send_fn({"type": "generating_strategies", "message": "Figuring out how to detect this..."})

    loop = asyncio.get_event_loop()
    plan = await loop.run_in_executor(None, lambda: generate_strategies(task))

    session = RecordingSession(task=task)
    session.strategy_plan = plan
    session.strategies = plan.get("strategies", [])
    session.tracking_state = TrackingState()
    session.active = True

    strategy_names = [s.get("name", "?") for s in session.strategies]
    await send_fn({
        "type": "strategies_ready",
        "proxy_signal": plan.get("proxy_signal", "movement"),
        "what_counts": plan.get("what_counts_as_event", "each motion event"),
        "setup_instructions": plan.get("setup_instructions", "Position camera to see the movement clearly."),
        "strategies": strategy_names,
        "current_strategy": strategy_names[0] if strategy_names else "motion tracker",
        "message": plan.get("setup_instructions", "Ready to record.")
    })

    return session


async def process_chunk(session: RecordingSession, send_fn: Callable, loop) -> bool:
    """
    Process a completed chunk of frames.
    Returns True if should continue, False if unrecoverable error.
    """
    if not session.frame_buffer:
        return True

    strategy = session.current_strategy
    if not strategy:
        await send_fn({"type": "error", "message": "No strategy available."})
        return False

    chunk_events = 0
    chunk_motion_frames = 0
    prev_event_count = session.tracking_state.event_count

    for b64 in session.frame_buffer:
        frame = decode_frame(b64)
        if frame is None:
            continue
        result = process_frame(frame, session.tracking_state, strategy)
        if result["motion"]:
            chunk_motion_frames += 1
        if result["event"]:
            chunk_events += 1

    # Save a keyframe from this chunk
    if session.frame_buffer:
        session.keyframes.append(session.frame_buffer[len(session.frame_buffer)//2])

    new_events = session.tracking_state.event_count - prev_event_count
    motion_ratio = chunk_motion_frames / max(1, len(session.frame_buffer))
    struggling = is_struggling(session.tracking_state, session.total_frames)

    chunk_num = len(session.chunk_log) + 1
    chunk_record = {
        "chunk": chunk_num,
        "events_in_chunk": new_events,
        "strategy": strategy.name,
        "motion_ratio": round(motion_ratio, 2),
        "struggling": struggling
    }
    session.chunk_log.append(chunk_record)
    if strategy.name not in session.strategies_used:
        session.strategies_used.append(strategy.name)

    session.total_events = session.tracking_state.event_count
    session.frame_buffer = []

    # Send live chunk result
    await send_fn({
        "type": "chunk_result",
        "chunk": chunk_num,
        "events_this_chunk": new_events,
        "total_events": session.total_events,
        "strategy": strategy.name,
        "motion_ratio": round(motion_ratio, 2),
        "struggling": struggling,
        "duration": round(session.duration, 1),
        "message": f"{'⚡ ' if new_events else ''}Chunk {chunk_num}: {new_events} events | Total: {session.total_events}"
    })

    # Handle struggling
    if struggling:
        session.struggle_chunks += 1

        if session.struggle_chunks >= MAX_STRUGGLE_CHUNKS:
            # Try next strategy first
            if session.current_strategy_idx + 1 < len(session.strategies):
                session.current_strategy_idx += 1
                session.tracking_state = TrackingState()  # reset for new strategy
                session.struggle_chunks = 0
                new_strat = session.current_strategy
                await send_fn({
                    "type": "strategy_switch",
                    "strategy": new_strat.name if new_strat else "fallback",
                    "message": f"Switching approach → {new_strat.name if new_strat else 'fallback'}"
                })
            else:
                # All strategies exhausted — ask Claude
                await send_fn({"type": "asking_claude", "message": "Consulting AI for guidance..."})
                keyframes = list(session.keyframes)
                guidance = await loop.run_in_executor(
                    None,
                    lambda: ask_claude_when_stuck(
                        keyframes, session.task, strategy.name,
                        chunk_num, session.total_events
                    )
                )
                if guidance.get("action") == "error":
                    await send_fn({
                        "type": "detection_issue",
                        "message": guidance.get("message", "Cannot detect events."),
                        "user_instruction": guidance.get("user_instruction", "Try adjusting camera angle."),
                        "total_events": session.total_events
                    })
                    return False
                else:
                    # Apply Claude's suggestion
                    new_method = guidance.get("suggested_method", "optical_flow")
                    new_dir = guidance.get("suggested_direction", "any")
                    session.strategies.append({
                        "name": f"claude_suggested_{new_method}",
                        "method": new_method,
                        "reference_ratio": 0.5,
                        "min_displacement": guidance.get("min_displacement", 0.1)
                    })
                    session.strategy_plan["direction"] = new_dir
                    session.current_strategy_idx = len(session.strategies) - 1
                    session.tracking_state = TrackingState()
                    session.struggle_chunks = 0
                    await send_fn({
                        "type": "strategy_switch",
                        "strategy": f"claude_suggested_{new_method}",
                        "message": guidance.get("message", "Trying AI-suggested approach..."),
                        "user_instruction": guidance.get("user_instruction", "")
                    })
    else:
        session.struggle_chunks = max(0, session.struggle_chunks - 1)

    return True


async def finalize_recording(session: RecordingSession, send_fn: Callable, loop) -> dict:
    """Process any remaining frames and compile final report via Claude."""
    # Process remaining frames
    if session.frame_buffer:
        await process_chunk(session, send_fn, loop)

    await send_fn({
        "type": "compiling_report",
        "message": f"Recording complete. Compiling report for {session.total_events} detected events..."
    })

    last_keyframe = list(session.keyframes)[-1] if session.keyframes else None

    report = await loop.run_in_executor(
        None,
        lambda: compile_final_report(
            session.task,
            session.total_events,
            session.chunk_log,
            session.strategies_used,
            session.duration,
            last_keyframe
        )
    )

    report["type"] = "final_report"
    report["duration"] = round(session.duration, 1)
    report["chunks_processed"] = len(session.chunk_log)
    report["strategies_used"] = session.strategies_used

    return report
