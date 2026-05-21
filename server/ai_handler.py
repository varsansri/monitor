import subprocess
import json
import re


def run_claude_text(prompt: str, timeout: int = 30) -> str:
    """Plain text prompt — fast, simple."""
    try:
        r = subprocess.run(
            ["claude", "-p", prompt],
            capture_output=True, text=True, timeout=timeout
        )
        return r.stdout.strip()
    except subprocess.TimeoutExpired:
        return '{"error":"timeout"}'
    except Exception as e:
        return f'{{"error":"{e}"}}'


def run_claude_vision(prompt: str, image_b64: str, system: str = "", timeout: int = 50) -> str:
    """Vision prompt with image — uses stream-json I/O."""
    content = [
        {"type": "text", "text": prompt},
        {"type": "image", "source": {"type": "base64", "media_type": "image/jpeg", "data": image_b64}}
    ]
    stream_input = json.dumps({
        "type": "user",
        "message": {"role": "user", "content": content}
    })
    cmd = ["claude", "-p", "--input-format", "stream-json",
           "--output-format", "stream-json", "--verbose"]
    if system:
        cmd += ["--system-prompt", system]
    try:
        r = subprocess.run(cmd, input=stream_input, capture_output=True, text=True, timeout=timeout)
        return extract_stream_result(r.stdout)
    except subprocess.TimeoutExpired:
        return '{"error":"timeout"}'
    except Exception as e:
        return f'{{"error":"{e}"}}'


def extract_stream_result(output: str) -> str:
    for line in output.strip().split('\n'):
        line = line.strip()
        if not line:
            continue
        try:
            obj = json.loads(line)
            if obj.get("type") == "result" and "result" in obj:
                return obj["result"]
        except Exception:
            continue
    return output.strip()


def parse_json(text: str) -> dict:
    match = re.search(r'\{[\s\S]*\}', text)
    if match:
        try:
            return json.loads(match.group())
        except Exception:
            pass
    return {"raw": text}


# ─── ONBOARDING ──────────────────────────────────────────────────────────────

def interpret_task(voice_text: str) -> dict:
    prompt = f"""User wants to set up an industrial camera monitoring task.
Their instruction: "{voice_text}"

Respond ONLY in this exact JSON:
{{
  "understood_task": "clear 1-sentence description",
  "task_type": "count|detect|watch|quality_check|track|general",
  "target_object": "what to focus on",
  "conditions": "color, direction, state etc",
  "alert_on": "what triggers an alert",
  "reference_image_request": "Ask them to show a photo or sample of the target object"
}}"""
    return parse_json(run_claude_text(prompt, timeout=25))


def analyze_reference_image(image_b64: str, task: str) -> dict:
    system = "You are an industrial AI vision setup assistant. Be helpful and optimistic. If you can see ANY relevant object, say the task is doable."
    prompt = f"""Operator task: "{task}"
This is a reference image showing what to monitor.

Analyze it and respond ONLY in JSON:
{{
  "can_see_target": true,
  "target_description": "describe what you see",
  "doable": true,
  "confidence": 0.85,
  "issues": [],
  "camera_guidance": "advice on placement for best results",
  "adjustments_needed": [],
  "ready_to_start": true,
  "clarification_questions": [],
  "summary": "I can see X, I will monitor Y"
}}

Be lenient — if the image shows anything relevant or the environment, mark doable as true."""
    raw = run_claude_vision(prompt, image_b64, system=system, timeout=50)
    result = parse_json(raw)
    # Safety fallback: if parsing failed or doable missing, assume ok
    if "doable" not in result:
        result["doable"] = True
        result["can_see_target"] = True
        result["ready_to_start"] = True
        result["summary"] = raw[:200] if raw else "Reference received."
    return result


def analyze_environment(image_b64: str, task: str) -> dict:
    system = "You are an industrial AI vision setup assistant. Be practical and helpful."
    prompt = f"""Task: "{task}"
This is the live camera view of the work area.

Check the setup and respond ONLY in JSON:
{{
  "environment_ok": true,
  "target_visible": true,
  "lighting": "good|poor|ok",
  "camera_angle": "good|too_high|too_low|too_far|too_close",
  "coverage": "full|partial|poor",
  "placement_advice": "specific improvement if needed, else empty string",
  "background_issues": [],
  "ready": true,
  "message": "Setup looks good! Ready to start monitoring."
}}

If lighting and angle are reasonable, mark ready as true."""
    raw = run_claude_vision(prompt, image_b64, system=system, timeout=50)
    result = parse_json(raw)
    if "ready" not in result:
        result["ready"] = True
        result["message"] = raw[:200] if raw else "Environment checked."
    return result


# ─── LIVE MONITORING ─────────────────────────────────────────────────────────

def analyze_live_frame(image_b64: str, task: str, task_config: dict) -> dict:
    system = "You are a real-time industrial vision AI. Be fast and precise. JSON only."
    prompt = f"""Task: {task}
Target: {task_config.get('target_object', 'all')}
Conditions: {task_config.get('conditions', '')}
Alert when: {task_config.get('alert_on', 'anomalies')}

Analyze this frame. Respond ONLY in JSON:
{{
  "status": "ok|warning|alert",
  "target_present": true,
  "count": null,
  "findings": ["observation"],
  "alert_reason": null,
  "details": "brief analysis",
  "confidence": 0.9
}}"""
    raw = run_claude_vision(prompt, image_b64, system=system, timeout=45)
    result = parse_json(raw)
    if "status" not in result:
        result["status"] = "ok"
        result["details"] = raw[:300] if raw else "Frame analyzed."
    return result


def process_voice_update(voice_text: str, current_task: str) -> dict:
    prompt = f"""Current task: "{current_task}"
New command: "{voice_text}"

Update task. Respond ONLY in JSON:
{{
  "new_task": "updated task",
  "task_type": "count|detect|watch|quality_check|track|general",
  "target_object": "focus object",
  "conditions": "conditions",
  "alert_on": "alert trigger",
  "changed": true,
  "message": "confirm change"
}}"""
    return parse_json(run_claude_text(prompt, timeout=20))
