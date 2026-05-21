"""
OpenCV-based local vision engine.
Runs at full camera speed with no AI calls — pure computer vision.
"""
import cv2
import numpy as np
import base64
from collections import deque
from dataclasses import dataclass, field
from typing import Optional


@dataclass
class StrategyConfig:
    name: str
    method: str          # motion_centroid | zone_transition | optical_flow
    direction: str       # left_to_right | right_to_left | top_to_bottom | any
    reference_ratio: float = 0.5   # crossing line position (0-1)
    min_displacement: float = 0.15  # min movement to count as event
    zone_count: int = 3


@dataclass
class TrackingState:
    positions: deque = field(default_factory=lambda: deque(maxlen=90))
    event_count: int = 0
    last_event_frame: int = 0
    min_frames_between_events: int = 8
    struggling_frames: int = 0
    motion_detected_frames: int = 0
    reference_set: bool = False
    reference_x: float = 0.5
    reference_y: float = 0.5
    prev_gray: Optional[np.ndarray] = None
    bg_subtractor: object = None
    strategy_confidence: float = 1.0

    def __post_init__(self):
        self.bg_subtractor = cv2.createBackgroundSubtractorMOG2(
            history=30, varThreshold=40, detectShadows=False
        )


def decode_frame(b64: str) -> Optional[np.ndarray]:
    try:
        data = base64.b64decode(b64)
        arr = np.frombuffer(data, np.uint8)
        return cv2.imdecode(arr, cv2.IMREAD_COLOR)
    except Exception:
        return None


def process_frame(frame: np.ndarray, state: TrackingState, strategy: StrategyConfig) -> dict:
    h, w = frame.shape[:2]
    result = {"event": False, "motion": False, "centroid": None, "confidence": 0.0, "debug": ""}

    if strategy.method == "motion_centroid":
        return _motion_centroid(frame, w, h, state, strategy, result)
    elif strategy.method == "zone_transition":
        return _zone_transition(frame, w, h, state, strategy, result)
    elif strategy.method == "optical_flow":
        return _optical_flow(frame, w, h, state, strategy, result)

    return result


def _motion_centroid(frame, w, h, state, strategy, result):
    """
    Background subtraction → find largest moving blob → track centroid.
    Count event when centroid crosses reference line in expected direction.
    """
    fg = state.bg_subtractor.apply(frame)
    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5))
    fg = cv2.morphologyEx(fg, cv2.MORPH_OPEN, kernel)
    fg = cv2.dilate(fg, kernel, iterations=2)

    contours, _ = cv2.findContours(fg, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    contours = [c for c in contours if cv2.contourArea(c) > 500]

    if not contours:
        state.struggling_frames += 1
        result["debug"] = "no_motion"
        return result

    state.motion_detected_frames += 1
    largest = max(contours, key=cv2.contourArea)
    M = cv2.moments(largest)
    if M["m00"] == 0:
        return result

    cx = M["m10"] / M["m00"] / w   # normalized 0-1
    cy = M["m01"] / M["m00"] / h
    result["motion"] = True
    result["centroid"] = (cx, cy)

    if not state.reference_set and len(state.positions) > 15:
        xs = [p[0] for p in state.positions]
        state.reference_x = float(np.mean(xs))
        state.reference_set = True

    state.positions.append((cx, cy))

    if len(state.positions) < 6:
        return result

    recent = list(state.positions)[-12:]
    dx = recent[-1][0] - recent[0][0]
    dy = recent[-1][1] - recent[0][1]
    displacement = abs(dx) if strategy.direction in ("left_to_right", "right_to_left") else abs(dy)

    direction_ok = (
        (strategy.direction == "left_to_right" and dx > 0) or
        (strategy.direction == "right_to_left" and dx < 0) or
        (strategy.direction == "top_to_bottom" and dy > 0) or
        (strategy.direction == "any" and displacement > 0)
    )

    frames_since_last = len(state.positions) - state.last_event_frame
    if (displacement >= strategy.min_displacement and
            direction_ok and
            frames_since_last >= state.min_frames_between_events):

        # Check crossing reference line
        positions_x = [p[0] for p in recent]
        crossed = False
        ref = strategy.reference_ratio
        if strategy.direction == "left_to_right":
            crossed = min(positions_x) < ref < max(positions_x)
        elif strategy.direction == "right_to_left":
            crossed = max(positions_x) > ref > min(positions_x)
        else:
            crossed = displacement >= strategy.min_displacement

        if crossed or displacement >= strategy.min_displacement * 1.5:
            state.event_count += 1
            state.last_event_frame = len(state.positions)
            state.struggling_frames = 0
            result["event"] = True
            result["confidence"] = min(1.0, displacement / 0.4)
            result["debug"] = f"event dx={dx:.2f} disp={displacement:.2f}"

    return result


def _zone_transition(frame, w, h, state, strategy, result):
    """
    Divide frame into zones. Count event when motion moves from one zone to next.
    Simpler, works when centroid tracking is unreliable.
    """
    fg = state.bg_subtractor.apply(frame)
    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (7, 7))
    fg = cv2.morphologyEx(fg, cv2.MORPH_OPEN, kernel)

    zones = strategy.zone_count
    zone_width = w // zones
    zone_activity = []
    for i in range(zones):
        zone_slice = fg[:, i*zone_width:(i+1)*zone_width]
        activity = np.sum(zone_slice > 0) / (zone_width * h)
        zone_activity.append(activity)

    if max(zone_activity) < 0.01:
        state.struggling_frames += 1
        result["debug"] = "no_zone_activity"
        return result

    result["motion"] = True
    active_zone = int(np.argmax(zone_activity))
    cx = (active_zone + 0.5) / zones
    state.positions.append((cx, 0.5))

    if len(state.positions) < 8:
        return result

    recent = list(state.positions)[-16:]
    zone_seq = [int(p[0] * zones) for p in recent]
    start_zone = zone_seq[0]
    end_zone = zone_seq[-1]

    frames_since_last = len(state.positions) - state.last_event_frame
    moved_zones = end_zone - start_zone
    expected = zones - 1 if strategy.direction == "left_to_right" else -(zones - 1)

    if (abs(moved_zones) >= max(1, zones // 2) and
            frames_since_last >= state.min_frames_between_events):
        state.event_count += 1
        state.last_event_frame = len(state.positions)
        state.struggling_frames = 0
        result["event"] = True
        result["confidence"] = abs(moved_zones) / zones
        result["debug"] = f"zone {start_zone}→{end_zone}"

    return result


def _optical_flow(frame, w, h, state, strategy, result):
    """
    Dense optical flow — detect dominant motion direction across whole frame.
    Most reliable fallback for any kind of movement.
    """
    gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
    gray = cv2.GaussianBlur(gray, (21, 21), 0)

    if state.prev_gray is None or state.prev_gray.shape != gray.shape:
        state.prev_gray = gray
        return result

    flow = cv2.calcOpticalFlowFarneback(
        state.prev_gray, gray, None,
        pyr_scale=0.5, levels=3, winsize=15,
        iterations=3, poly_n=5, poly_sigma=1.2, flags=0
    )
    state.prev_gray = gray

    magnitude, angle = cv2.cartToPolar(flow[..., 0], flow[..., 1])
    mean_mag = float(np.mean(magnitude))

    if mean_mag < 0.5:
        result["debug"] = "flow_low"
        return result

    result["motion"] = True
    mean_dx = float(np.mean(flow[..., 0]))
    mean_dy = float(np.mean(flow[..., 1]))

    cx = 0.5 + mean_dx / w
    state.positions.append((cx, 0.5))

    frames_since_last = len(state.positions) - state.last_event_frame
    displacement = abs(mean_dx) / w * 10

    direction_ok = (
        (strategy.direction == "left_to_right" and mean_dx > 2) or
        (strategy.direction == "right_to_left" and mean_dx < -2) or
        (strategy.direction == "any" and mean_mag > 2)
    )

    if (direction_ok and mean_mag > 2.0 and
            frames_since_last >= state.min_frames_between_events):
        state.event_count += 1
        state.last_event_frame = len(state.positions)
        state.struggling_frames = 0
        result["event"] = True
        result["confidence"] = min(1.0, mean_mag / 5.0)
        result["debug"] = f"flow dx={mean_dx:.1f} mag={mean_mag:.1f}"

    return result


def is_struggling(state: TrackingState, total_frames: int) -> bool:
    if total_frames < 20:
        return False
    motion_ratio = state.motion_detected_frames / max(1, total_frames)
    return state.struggling_frames > 15 or (total_frames > 30 and motion_ratio < 0.1)


def get_chunk_summary(state: TrackingState, chunk_frames: int) -> dict:
    motion_ratio = state.motion_detected_frames / max(1, chunk_frames)
    return {
        "events_in_chunk": 0,
        "total_events": state.event_count,
        "motion_ratio": round(motion_ratio, 2),
        "struggling": is_struggling(state, chunk_frames),
        "confidence": round(state.strategy_confidence, 2)
    }
