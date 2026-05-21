"""
Universal OpenCV vision engine.
All behaviour driven by strategy spec — nothing hardcoded to a specific task.
"""
import cv2
import numpy as np
import base64
from collections import deque
from dataclasses import dataclass, field
from typing import Optional


# ── STRATEGY SPEC ─────────────────────────────────────────────────────────────
@dataclass
class StrategySpec:
    name: str
    detection_type: str       # motion_sweep | zone_crossing | state_cycle | presence_change | motion_burst | size_change
    focus_region: str = "full"   # full | left | right | top | bottom | center | top_left | top_right | bottom_left | bottom_right
    motion_direction: str = "any"  # any | left_to_right | right_to_left | top_to_bottom | bottom_to_top | inward | outward
    reference_position: float = 0.5   # 0-1, where the counting line/zone boundary is
    min_displacement: float = 0.12    # minimum movement to count
    sensitivity: float = 0.5          # 0-1, higher = easier to trigger
    min_object_size: float = 0.02     # min blob area relative to frame
    cycle_axis: str = "y"             # for state_cycle: x or y
    burst_threshold: float = 0.03     # for motion_burst: motion level that counts as active


# ── TRACKING STATE ─────────────────────────────────────────────────────────────
@dataclass
class TrackingState:
    positions: deque = field(default_factory=lambda: deque(maxlen=120))
    motion_history: deque = field(default_factory=lambda: deque(maxlen=60))
    size_history: deque = field(default_factory=lambda: deque(maxlen=60))
    event_count: int = 0
    last_event_pos: int = 0
    total_frames: int = 0
    motion_frames: int = 0
    consecutive_empty: int = 0
    calibration_frames: int = 0
    baseline_motion: float = 0.0
    bg_subtractor: object = None
    prev_gray: Optional[np.ndarray] = None
    # cycle tracking
    cycle_phase: str = "unknown"  # up | down | left | right
    cycle_peak: float = 0.0
    cycle_valley: float = 1.0
    # sensitivity auto-tune
    auto_sensitivity: float = 1.0  # multiplier applied to thresholds
    adjustments: int = 0

    def __post_init__(self):
        self.bg_subtractor = cv2.createBackgroundSubtractorMOG2(
            history=50, varThreshold=30, detectShadows=False
        )

    @property
    def cooldown(self) -> int:
        return max(6, int(15 * (1.0 - self.auto_sensitivity)))


# ── FRAME DECODE ──────────────────────────────────────────────────────────────
def decode_frame(b64: str) -> Optional[np.ndarray]:
    try:
        data = base64.b64decode(b64)
        arr = np.frombuffer(data, np.uint8)
        return cv2.imdecode(arr, cv2.IMREAD_COLOR)
    except Exception:
        return None


def crop_region(frame: np.ndarray, region: str) -> np.ndarray:
    h, w = frame.shape[:2]
    regions = {
        "full":         (0,    w,    0,    h),
        "left":         (0,    w//2, 0,    h),
        "right":        (w//2, w,    0,    h),
        "top":          (0,    w,    0,    h//2),
        "bottom":       (0,    w,    h//2, h),
        "center":       (w//4, 3*w//4, h//4, 3*h//4),
        "top_left":     (0,    w//2, 0,    h//2),
        "top_right":    (w//2, w,    0,    h//2),
        "bottom_left":  (0,    w//2, h//2, h),
        "bottom_right": (w//2, w,    h//2, h),
    }
    x1, x2, y1, y2 = regions.get(region, (0, w, 0, h))
    return frame[y1:y2, x1:x2]


def get_fg_blobs(frame: np.ndarray, state: TrackingState, min_area_ratio: float = 0.02):
    """Background subtraction → clean up → return contours and largest blob centroid."""
    fg = state.bg_subtractor.apply(frame)
    k = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5))
    fg = cv2.morphologyEx(fg, cv2.MORPH_OPEN, k)
    fg = cv2.dilate(fg, k, iterations=2)
    contours, _ = cv2.findContours(fg, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    h, w = frame.shape[:2]
    frame_area = h * w
    contours = [c for c in contours if cv2.contourArea(c) > min_area_ratio * frame_area * 500]
    return contours, fg


def centroid(contour) -> tuple:
    M = cv2.moments(contour)
    if M["m00"] == 0:
        return (0.5, 0.5)
    return (M["m10"] / M["m00"], M["m01"] / M["m00"])


# ── MAIN PROCESS FUNCTION ─────────────────────────────────────────────────────
def process_frame(frame: np.ndarray, state: TrackingState, spec: StrategySpec) -> dict:
    state.total_frames += 1
    roi = crop_region(frame, spec.focus_region)
    h, w = roi.shape[:2]

    result = {
        "event": False, "motion": False,
        "centroid": None, "confidence": 0.0,
        "debug": "", "motion_level": 0.0
    }

    dt = spec.detection_type
    if   dt == "motion_sweep":      _motion_sweep(roi, w, h, state, spec, result)
    elif dt == "zone_crossing":     _zone_crossing(roi, w, h, state, spec, result)
    elif dt == "state_cycle":       _state_cycle(roi, w, h, state, spec, result)
    elif dt == "presence_change":   _presence_change(roi, w, h, state, spec, result)
    elif dt == "motion_burst":      _motion_burst(roi, w, h, state, spec, result)
    elif dt == "size_change":       _size_change(roi, w, h, state, spec, result)
    else:                           _motion_sweep(roi, w, h, state, spec, result)  # default

    if result["motion"]:
        state.motion_frames += 1
        state.consecutive_empty = 0
    else:
        state.consecutive_empty += 1

    return result


# ── DETECTION TYPES ───────────────────────────────────────────────────────────

def _motion_sweep(roi, w, h, state, spec, result):
    """
    Track largest moving blob's centroid. Count when it sweeps past reference line.
    Best for: hand sweeps, swiping motions, page turns, object passes.
    """
    min_area = spec.min_object_size * w * h
    contours, fg = get_fg_blobs(roi, state, spec.min_object_size)
    if not contours:
        result["debug"] = "no_blob"
        return

    result["motion"] = True
    largest = max(contours, key=cv2.contourArea)
    cx, cy = centroid(largest)
    nx, ny = cx / w, cy / h  # normalized
    result["centroid"] = (nx, ny)
    result["motion_level"] = float(np.sum(fg > 0)) / (w * h)
    state.positions.append((nx, ny, state.total_frames))

    if len(state.positions) < 5:
        return

    recent = list(state.positions)[-20:]
    dx = recent[-1][0] - recent[0][0]
    dy = recent[-1][1] - recent[0][1]
    displacement = abs(dx) if spec.motion_direction in ("left_to_right","right_to_left","any") else abs(dy)

    threshold = spec.min_displacement * (2.0 - state.auto_sensitivity)
    dir_ok = _direction_ok(dx, dy, spec.motion_direction)
    frames_since = state.total_frames - state.last_event_pos

    if displacement >= threshold and dir_ok and frames_since >= state.cooldown:
        ref = spec.reference_position
        xs = [p[0] for p in recent]
        crossed = min(xs) < ref < max(xs) if spec.motion_direction in ("left_to_right","right_to_left") else True
        if crossed or displacement >= threshold * 1.4:
            state.event_count += 1
            state.last_event_pos = state.total_frames
            result["event"] = True
            result["confidence"] = min(1.0, displacement / 0.35)
            result["debug"] = f"sweep dx={dx:.2f} dy={dy:.2f}"


def _zone_crossing(roi, w, h, state, spec, result):
    """
    Count objects crossing a virtual line in the frame.
    Best for: people through a door, boxes on a belt, cars at a gate.
    """
    contours, fg = get_fg_blobs(roi, state, spec.min_object_size)
    if not contours:
        result["debug"] = "no_blob"
        return

    result["motion"] = True
    result["motion_level"] = float(np.sum(fg > 0)) / (w * h)

    ref = spec.reference_position
    axis = spec.cycle_axis  # 'x' for vertical line, 'y' for horizontal line

    for c in contours:
        cx, cy = centroid(c)
        nx, ny = cx / w, cy / h
        state.positions.append((nx, ny, state.total_frames))

    if len(state.positions) < 6:
        return

    # Check if any blob recently crossed the reference line
    recent = list(state.positions)[-15:]
    frames_since = state.total_frames - state.last_event_pos
    if frames_since < state.cooldown:
        return

    if axis == "x":  # vertical crossing line
        vals = [p[0] for p in recent]
    else:            # horizontal crossing line
        vals = [p[1] for p in recent]

    if len(vals) < 4:
        return

    mid = len(vals) // 2
    before_side = np.mean(vals[:mid])
    after_side = np.mean(vals[mid:])
    threshold = spec.min_displacement * (2.0 - state.auto_sensitivity) * 0.5

    crossed = abs(before_side - ref) > threshold and abs(after_side - ref) < threshold * 2
    direction_cross = _direction_ok(after_side - before_side, 0, spec.motion_direction)

    if crossed and direction_cross:
        state.event_count += 1
        state.last_event_pos = state.total_frames
        result["event"] = True
        result["confidence"] = 0.8
        result["debug"] = f"crossing at {ref:.2f}"


def _state_cycle(roi, w, h, state, spec, result):
    """
    Count repetitions of a cycle: up→down→up or left→right→left.
    Best for: push-ups, machine strokes, arm raises, door open/close.
    """
    contours, fg = get_fg_blobs(roi, state, spec.min_object_size)
    if not contours:
        # Try optical flow as fallback
        gray = cv2.cvtColor(roi, cv2.COLOR_BGR2GRAY)
        if state.prev_gray is not None and state.prev_gray.shape == gray.shape:
            diff = cv2.absdiff(gray, state.prev_gray)
            motion = float(np.mean(diff)) / 255.0
            if motion < 0.01:
                state.prev_gray = gray
                result["debug"] = "no_motion"
                return
        state.prev_gray = cv2.cvtColor(roi, cv2.COLOR_BGR2GRAY)
        result["debug"] = "no_blob"
        return

    result["motion"] = True
    largest = max(contours, key=cv2.contourArea)
    cx, cy = centroid(largest)
    nx, ny = cx / w, cy / h
    result["centroid"] = (nx, ny)
    result["motion_level"] = float(np.sum(fg > 0)) / (w * h)

    track_val = ny if spec.cycle_axis == "y" else nx
    state.positions.append((nx, ny, state.total_frames))
    state.motion_history.append(track_val)

    if len(state.motion_history) < 12:
        return

    # Detect direction change (peak/valley = one rep)
    recent = list(state.motion_history)[-12:]
    mid = len(recent) // 2
    first_half_mean = np.mean(recent[:mid])
    second_half_mean = np.mean(recent[mid:])
    full_range = max(recent) - min(recent)

    threshold = spec.min_displacement * (2.0 - state.auto_sensitivity)
    frames_since = state.total_frames - state.last_event_pos
    swing = abs(second_half_mean - first_half_mean)

    if full_range >= threshold and swing >= threshold * 0.5 and frames_since >= state.cooldown:
        # Direction reversed → count one cycle
        if state.cycle_phase == "unknown":
            state.cycle_phase = "down" if second_half_mean > first_half_mean else "up"
        elif state.cycle_phase == "down" and second_half_mean < first_half_mean:
            state.cycle_phase = "up"
            state.event_count += 1
            state.last_event_pos = state.total_frames
            result["event"] = True
            result["confidence"] = min(1.0, full_range / 0.4)
            result["debug"] = f"cycle range={full_range:.2f}"
        elif state.cycle_phase == "up" and second_half_mean > first_half_mean:
            state.cycle_phase = "down"


def _presence_change(roi, w, h, state, spec, result):
    """
    Count objects appearing or disappearing in a zone.
    Best for: items placed on table, removed from shelf, stacked.
    """
    contours, fg = get_fg_blobs(roi, state, spec.min_object_size)
    fg_ratio = float(np.sum(fg > 0)) / (w * h)
    result["motion_level"] = fg_ratio
    state.motion_history.append(fg_ratio)

    if fg_ratio > 0.01:
        result["motion"] = True

    if len(state.motion_history) < 10:
        return

    recent = list(state.motion_history)
    # Calibrate baseline in first 30 frames
    if state.total_frames < 30:
        state.baseline_motion = np.mean(recent)
        return

    threshold = max(0.03, state.baseline_motion * 1.5) * (2.0 - state.auto_sensitivity)
    current = np.mean(recent[-5:])
    baseline = np.mean(recent[-20:-10]) if len(recent) >= 20 else state.baseline_motion
    change = abs(current - baseline)

    frames_since = state.total_frames - state.last_event_pos
    if change >= threshold and frames_since >= state.cooldown * 2:
        state.event_count += 1
        state.last_event_pos = state.total_frames
        result["event"] = True
        result["confidence"] = min(1.0, change / 0.15)
        result["debug"] = f"presence change={change:.3f}"


def _motion_burst(roi, w, h, state, spec, result):
    """
    Count distinct bursts of motion separated by stillness.
    Best for: tapping, clapping, machine cycles, button presses.
    """
    gray = cv2.cvtColor(roi, cv2.COLOR_BGR2GRAY)
    blur = cv2.GaussianBlur(gray, (15, 15), 0)

    if state.prev_gray is None or state.prev_gray.shape != blur.shape:
        state.prev_gray = blur
        return

    diff = cv2.absdiff(blur, state.prev_gray)
    state.prev_gray = blur
    motion_level = float(np.mean(diff)) / 255.0
    result["motion_level"] = motion_level
    state.motion_history.append(motion_level)

    threshold = spec.burst_threshold * (2.0 - state.auto_sensitivity)
    if motion_level > threshold:
        result["motion"] = True

    if len(state.motion_history) < 8:
        return

    recent = list(state.motion_history)
    # Detect burst: was still, now moving → count one
    was_still = all(m < threshold for m in recent[-8:-4])
    now_active = any(m > threshold * 1.5 for m in recent[-4:])
    frames_since = state.total_frames - state.last_event_pos

    if was_still and now_active and frames_since >= state.cooldown:
        state.event_count += 1
        state.last_event_pos = state.total_frames
        result["event"] = True
        result["confidence"] = min(1.0, max(recent[-4:]) / (threshold * 3))
        result["debug"] = f"burst peak={max(recent[-4:]):.4f}"


def _size_change(roi, w, h, state, spec, result):
    """
    Track size of largest moving object — count when it grows or shrinks significantly.
    Best for: stacking items, filling containers, pile growing.
    """
    contours, fg = get_fg_blobs(roi, state, spec.min_object_size)
    if not contours:
        result["debug"] = "no_blob"
        return

    result["motion"] = True
    total_area = sum(cv2.contourArea(c) for c in contours) / (w * h)
    result["motion_level"] = total_area
    state.size_history.append(total_area)

    if len(state.size_history) < 15:
        return

    recent = list(state.size_history)
    baseline = np.mean(recent[-15:-8])
    current = np.mean(recent[-4:])
    change_ratio = abs(current - baseline) / max(baseline, 0.001)

    threshold = spec.min_displacement * (2.0 - state.auto_sensitivity) * 2
    frames_since = state.total_frames - state.last_event_pos

    if change_ratio >= threshold and frames_since >= state.cooldown * 2:
        state.event_count += 1
        state.last_event_pos = state.total_frames
        result["event"] = True
        result["confidence"] = min(1.0, change_ratio / 0.5)
        result["debug"] = f"size change ratio={change_ratio:.2f}"


# ── HELPERS ───────────────────────────────────────────────────────────────────

def _direction_ok(dx: float, dy: float, direction: str) -> bool:
    if direction == "any":
        return True
    if direction == "left_to_right":  return dx > 0.02
    if direction == "right_to_left":  return dx < -0.02
    if direction == "top_to_bottom":  return dy > 0.02
    if direction == "bottom_to_top":  return dy < -0.02
    if direction == "inward":         return abs(dx) > 0.02 or abs(dy) > 0.02
    return True


def auto_tune(state: TrackingState, spec: StrategySpec) -> str:
    """
    If consecutive empty chunks → lower thresholds. Returns adjustment description.
    """
    if state.consecutive_empty > 25 and state.adjustments < 4:
        state.auto_sensitivity = min(0.95, state.auto_sensitivity + 0.15)
        state.adjustments += 1
        state.consecutive_empty = 0
        return f"sensitivity increased to {state.auto_sensitivity:.2f}"
    return ""


def is_struggling(state: TrackingState, total_frames: int) -> bool:
    if total_frames < 20:
        return False
    motion_ratio = state.motion_frames / max(1, total_frames)
    return state.consecutive_empty > 20 or (total_frames > 40 and motion_ratio < 0.08)


def chunk_summary(state: TrackingState, chunk_start_events: int) -> dict:
    return {
        "events_in_chunk": state.event_count - chunk_start_events,
        "total_events": state.event_count,
        "motion_ratio": round(state.motion_frames / max(1, state.total_frames), 2),
        "struggling": is_struggling(state, state.total_frames),
        "sensitivity": round(state.auto_sensitivity, 2),
        "adjustments": state.adjustments
    }
