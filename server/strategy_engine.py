"""
Claude-powered strategy generator.
Called once at task setup, and rarely when stuck.
"""
import json
from ai_handler import run_claude_text, run_claude_vision, parse_json


STRATEGY_METHODS = ["motion_centroid", "zone_transition", "optical_flow"]


def generate_strategies(task: str) -> dict:
    """
    Given a task, Claude figures out:
    1. What proxy signal to detect (hand, wrist, object — not the hard-to-see target)
    2. What direction/motion to track
    3. Ordered list of strategies to try
    """
    prompt = f"""You are setting up a computer vision tracking system.

Task: "{task}"

The camera cannot always directly detect the target object (e.g., a page is hard to see).
Instead, find an EASY-TO-DETECT PROXY — something visible that indicates the event happened.
Example: counting page turns → track HAND SWEEP from right to left.

Respond ONLY in JSON:
{{
  "proxy_signal": "what easy thing to track (e.g. hand movement, wrist sweep, object crossing)",
  "event_description": "what one event looks like in simple terms",
  "direction": "left_to_right|right_to_left|top_to_bottom|any",
  "strategies": [
    {{
      "name": "strategy name",
      "method": "motion_centroid|zone_transition|optical_flow",
      "reason": "why this works for this task",
      "reference_ratio": 0.5,
      "min_displacement": 0.15
    }},
    {{
      "name": "fallback strategy",
      "method": "zone_transition|optical_flow|motion_centroid",
      "reason": "simpler fallback",
      "reference_ratio": 0.5,
      "min_displacement": 0.1
    }},
    {{
      "name": "last resort",
      "method": "optical_flow",
      "reason": "always detects some motion",
      "reference_ratio": 0.5,
      "min_displacement": 0.08
    }}
  ],
  "setup_instructions": "Brief instruction to user: how to position hands/object for best detection",
  "what_counts_as_event": "simple description of exactly what triggers a count"
}}"""

    raw = run_claude_text(prompt, timeout=30)
    result = parse_json(raw)

    # Fallback if Claude response is incomplete
    if "strategies" not in result:
        result = {
            "proxy_signal": "hand movement",
            "direction": "any",
            "strategies": [
                {"name": "motion tracker", "method": "motion_centroid",
                 "reference_ratio": 0.5, "min_displacement": 0.15},
                {"name": "zone detector", "method": "zone_transition",
                 "reference_ratio": 0.5, "min_displacement": 0.1},
                {"name": "flow detector", "method": "optical_flow",
                 "reference_ratio": 0.5, "min_displacement": 0.08}
            ],
            "setup_instructions": "Make sure the movement is visible in the camera frame.",
            "what_counts_as_event": "Each clear motion detected"
        }

    return result


def ask_claude_when_stuck(keyframes_b64: list, task: str, current_strategy: str,
                          chunk_count: int, event_count: int) -> dict:
    """
    Called when OpenCV is struggling. Send a few keyframes to Claude for guidance.
    Returns: new strategy suggestion or error message.
    """
    frame_b64 = keyframes_b64[-1] if keyframes_b64 else None
    if not frame_b64:
        return {"action": "error", "message": "Cannot see anything in the camera feed."}

    prompt = f"""I'm tracking: "{task}"
Current strategy "{current_strategy}" is struggling after {chunk_count} chunks.
Events detected so far: {event_count}

Looking at this camera frame, what should I track instead?
Respond ONLY in JSON:
{{
  "can_detect": true,
  "suggested_method": "motion_centroid|zone_transition|optical_flow",
  "suggested_direction": "left_to_right|right_to_left|any",
  "min_displacement": 0.1,
  "action": "switch_strategy|error|continue",
  "message": "Brief explanation to show user",
  "user_instruction": "Tell user what to do to help detection"
}}"""

    raw = run_claude_vision(prompt, frame_b64, timeout=40)
    result = parse_json(raw)
    if "action" not in result:
        result["action"] = "continue"
        result["message"] = "Trying a different approach..."
    return result


def compile_final_report(task: str, total_events: int, chunk_log: list,
                         strategies_used: list, duration_sec: float,
                         keyframe_b64: str = None) -> dict:
    """
    Called once at end of recording.
    Claude gets all chunk data + optional final frame → generates full report.
    """
    chunk_summary = []
    for i, c in enumerate(chunk_log):
        chunk_summary.append(f"Chunk {i+1}: {c.get('events_in_chunk',0)} events, "
                             f"strategy={c.get('strategy','?')}, "
                             f"motion={c.get('motion_ratio',0):.0%}")

    prompt = f"""Task: "{task}"
Recording duration: {duration_sec:.1f} seconds
Total events detected: {total_events}
Strategies used: {', '.join(strategies_used)}

Chunk-by-chunk log:
{chr(10).join(chunk_summary)}

Generate a final report. Respond ONLY in JSON:
{{
  "final_count": {total_events},
  "confidence": "high|medium|low",
  "summary": "2-3 sentence summary of what happened",
  "rate": "events per minute or per second if fast",
  "observations": ["list of notable observations"],
  "accuracy_note": "any caveats about accuracy",
  "recommendation": "how to improve accuracy next time if needed"
}}"""

    if keyframe_b64:
        raw = run_claude_vision(prompt, keyframe_b64, timeout=45)
    else:
        raw = run_claude_text(prompt, timeout=30)

    result = parse_json(raw)
    if "final_count" not in result:
        result = {
            "final_count": total_events,
            "confidence": "medium",
            "summary": f"Detected {total_events} events over {duration_sec:.1f} seconds.",
            "observations": [f"Used strategies: {', '.join(strategies_used)}"],
            "rate": f"{total_events / max(1, duration_sec/60):.1f} per minute"
        }
    return result
