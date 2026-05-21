"""
Claude-powered universal strategy engine.
Thinks about ANY task and produces a concrete detection spec for OpenCV.
"""
import json
from ai_handler import run_claude_text, run_claude_vision, parse_json
from vision_engine import StrategySpec


DETECTION_TYPES = ["motion_sweep", "zone_crossing", "state_cycle",
                   "presence_change", "motion_burst", "size_change"]

DETECTION_TYPE_GUIDE = """
detection_type options:
- motion_sweep: directional hand/object sweep (page turns, swipes, wiping)
- zone_crossing: object crosses a virtual line (people through door, boxes on belt, cars)
- state_cycle: repeating up/down or back/forth motion (push-ups, machine strokes, arm raises)
- presence_change: object appears or disappears in a zone (item placed/removed/stacked)
- motion_burst: bursts of motion separated by stillness (tapping, clapping, button presses)
- size_change: tracked object grows or shrinks (stacking, filling, pile growing)
"""


def generate_strategies(task: str) -> dict:
    """
    Claude thinks about the task and produces:
    1. What easy proxy signal to track instead of the hard target
    2. An ordered list of StrategySpecs from most to least appropriate
    3. Setup instructions for the user
    """
    prompt = f"""You are a computer vision expert setting up a camera detection system.

Task: "{task}"

{DETECTION_TYPE_GUIDE}

Think step by step:
1. What is the actual EVENT to count/detect?
2. What EASY-TO-SEE proxy indicates that event? (hands, arms, objects — not small/hidden things)
3. What detection type best matches?
4. What are 3 strategies from best to fallback?

Respond ONLY in JSON:
{{
  "event_description": "what one event looks like",
  "proxy_signal": "easy visible thing to track (e.g. hand sweep, arm movement, object crossing)",
  "why_proxy": "why this is easier to detect than the direct target",
  "motion_direction": "any|left_to_right|right_to_left|top_to_bottom|bottom_to_top",
  "cycle_axis": "x|y",
  "strategies": [
    {{
      "name": "descriptive name",
      "detection_type": "one of the 6 types above",
      "focus_region": "full|left|right|top|bottom|center|top_left|top_right|bottom_left|bottom_right",
      "motion_direction": "any|left_to_right|right_to_left|top_to_bottom|bottom_to_top",
      "reference_position": 0.5,
      "min_displacement": 0.15,
      "sensitivity": 0.6,
      "min_object_size": 0.03,
      "cycle_axis": "y",
      "burst_threshold": 0.03,
      "reason": "why this is the best first choice"
    }},
    {{
      "name": "fallback name",
      "detection_type": "different type",
      "focus_region": "full",
      "motion_direction": "any",
      "reference_position": 0.5,
      "min_displacement": 0.10,
      "sensitivity": 0.7,
      "min_object_size": 0.02,
      "cycle_axis": "y",
      "burst_threshold": 0.02,
      "reason": "simpler fallback"
    }},
    {{
      "name": "last resort",
      "detection_type": "motion_burst",
      "focus_region": "full",
      "motion_direction": "any",
      "reference_position": 0.5,
      "min_displacement": 0.08,
      "sensitivity": 0.85,
      "min_object_size": 0.01,
      "cycle_axis": "y",
      "burst_threshold": 0.015,
      "reason": "catches any motion when specific detection fails"
    }}
  ],
  "setup_instructions": "tell user exactly how to position camera and perform action",
  "what_counts_as_event": "simple plain-language description of exactly what triggers a count"
}}"""

    raw = run_claude_text(prompt, timeout=35)
    result = parse_json(raw)

    if "strategies" not in result or not result["strategies"]:
        result = _default_strategies(task)

    return result


def spec_from_dict(s: dict, global_direction: str = "any") -> StrategySpec:
    return StrategySpec(
        name=s.get("name", "strategy"),
        detection_type=s.get("detection_type", "motion_sweep"),
        focus_region=s.get("focus_region", "full"),
        motion_direction=s.get("motion_direction", global_direction),
        reference_position=float(s.get("reference_position", 0.5)),
        min_displacement=float(s.get("min_displacement", 0.15)),
        sensitivity=float(s.get("sensitivity", 0.6)),
        min_object_size=float(s.get("min_object_size", 0.03)),
        cycle_axis=s.get("cycle_axis", "y"),
        burst_threshold=float(s.get("burst_threshold", 0.03)),
    )


def ask_when_stuck(keyframes: list, task: str, strategy_name: str,
                   chunk_num: int, event_count: int, motion_ratio: float) -> dict:
    """
    Called when all strategies are struggling.
    Claude sees actual frames and decides what to do.
    """
    frame = keyframes[-1] if keyframes else None
    if not frame:
        return {"action": "error", "message": "Cannot see camera feed.", "user_instruction": "Check camera connection."}

    prompt = f"""I'm trying to detect: "{task}"
My current strategy "{strategy_name}" is struggling.
- Chunks processed: {chunk_num}
- Events detected: {event_count}
- Motion detected in frames: {motion_ratio:.0%}

Looking at this camera frame, what's wrong and what should I do?

Respond ONLY in JSON:
{{
  "can_detect": true,
  "problem": "what's going wrong (e.g. no motion visible, wrong region, too fast, too small)",
  "new_strategy": {{
    "detection_type": "motion_sweep|zone_crossing|state_cycle|presence_change|motion_burst|size_change",
    "focus_region": "full|center|left|right|top|bottom",
    "motion_direction": "any|left_to_right|right_to_left|top_to_bottom|bottom_to_top",
    "min_displacement": 0.08,
    "sensitivity": 0.8,
    "min_object_size": 0.01,
    "cycle_axis": "y",
    "burst_threshold": 0.015
  }},
  "action": "switch_strategy|error|ask_user",
  "message": "brief explanation",
  "user_instruction": "specific instruction to tell the user (e.g. move closer, slow down, use different hand)"
}}"""

    raw = run_claude_vision(prompt, frame, timeout=40)
    result = parse_json(raw)
    if "action" not in result:
        result["action"] = "switch_strategy"
        result["message"] = "Trying a different approach..."
    return result


def compile_report(task: str, total_events: int, chunk_log: list,
                   strategies_used: list, duration: float,
                   keyframe: str = None) -> dict:
    """Final report compiled by Claude from all chunk data."""
    log_text = "\n".join(
        f"Chunk {c['chunk']}: {c.get('events_in_chunk',0)} events | "
        f"strategy={c.get('strategy','?')} | motion={c.get('motion_ratio',0):.0%} | "
        f"sensitivity={c.get('sensitivity',1.0):.2f}"
        for c in chunk_log
    )

    prompt = f"""Task: "{task}"
Duration: {duration:.1f}s | Total events: {total_events} | Strategies: {', '.join(strategies_used)}

Chunk log:
{log_text}

Write a final monitoring report. Respond ONLY in JSON:
{{
  "final_count": {total_events},
  "confidence": "high|medium|low",
  "summary": "2-3 sentence summary of what was detected and how accurately",
  "rate": "e.g. 7 per minute or 1 every 8 seconds",
  "observations": ["specific notable observation 1", "observation 2"],
  "accuracy_note": "any important caveat about accuracy",
  "recommendation": "one specific tip to improve accuracy next time"
}}"""

    raw = run_claude_vision(prompt, keyframe, timeout=45) if keyframe else run_claude_text(prompt, timeout=30)
    result = parse_json(raw)
    if "final_count" not in result:
        result = {
            "final_count": total_events,
            "confidence": "medium",
            "summary": f"Detected {total_events} events over {duration:.1f} seconds.",
            "rate": f"{total_events/(max(1,duration)/60):.1f} per minute",
            "observations": [f"Strategies used: {', '.join(strategies_used)}"],
            "accuracy_note": "Auto-detection — verify critical counts manually.",
            "recommendation": "Ensure the motion is large and clear in frame."
        }
    return result


def _default_strategies(task: str) -> dict:
    return {
        "proxy_signal": "movement visible in frame",
        "event_description": "each clear motion event",
        "motion_direction": "any",
        "cycle_axis": "y",
        "strategies": [
            {"name": "motion sweep", "detection_type": "motion_sweep",
             "focus_region": "full", "motion_direction": "any",
             "reference_position": 0.5, "min_displacement": 0.12,
             "sensitivity": 0.6, "min_object_size": 0.03,
             "cycle_axis": "y", "burst_threshold": 0.03},
            {"name": "motion burst", "detection_type": "motion_burst",
             "focus_region": "full", "motion_direction": "any",
             "reference_position": 0.5, "min_displacement": 0.08,
             "sensitivity": 0.75, "min_object_size": 0.02,
             "cycle_axis": "y", "burst_threshold": 0.02},
            {"name": "state cycle", "detection_type": "state_cycle",
             "focus_region": "full", "motion_direction": "any",
             "reference_position": 0.5, "min_displacement": 0.08,
             "sensitivity": 0.85, "min_object_size": 0.01,
             "cycle_axis": "y", "burst_threshold": 0.015},
        ],
        "setup_instructions": "Position camera to clearly see the motion. Ensure good lighting.",
        "what_counts_as_event": "Each distinct motion detected"
    }
