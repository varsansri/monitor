import subprocess
import json
import re
import time


def run_claude(prompt: str, system: str = "", image_b64: str = "", timeout: int = 45) -> str:
    content = [{"type": "text", "text": prompt}]

    if image_b64:
        content.append({
            "type": "image",
            "source": {"type": "base64", "media_type": "image/jpeg", "data": image_b64}
        })

    stream_input = json.dumps({
        "type": "user",
        "message": {"role": "user", "content": content}
    })

    cmd = ["claude", "-p", "--input-format", "stream-json", "--output-format", "json"]
    if system:
        cmd += ["--system-prompt", system]

    try:
        result = subprocess.run(cmd, input=stream_input, capture_output=True, text=True, timeout=timeout)
        return extract_text(result.stdout)
    except subprocess.TimeoutExpired:
        return json.dumps({"error": "timeout"})
    except Exception as e:
        return json.dumps({"error": str(e)})


def extract_text(output: str) -> str:
    for line in output.strip().split('\n'):
        line = line.strip()
        if not line:
            continue
        try:
            obj = json.loads(line)
            if obj.get("type") == "result" and "result" in obj:
                return obj["result"]
            if "content" in obj:
                c = obj["content"]
                if isinstance(c, list):
                    return " ".join(x.get("text", "") for x in c if x.get("type") == "text")
                return str(c)
        except Exception:
            continue
    return output.strip()


def parse_json_response(text: str) -> dict:
    match = re.search(r'\{[\s\S]*\}', text)
    if match:
        try:
            return json.loads(match.group())
        except Exception:
            pass
    return {"raw": text}


# ─── ONBOARDING FLOW ────────────────────────────────────────────────────────

def interpret_task(voice_text: str) -> dict:
    """Step 1: Understand what the user wants to do."""
    prompt = f"""User wants to set up an industrial camera monitoring task.

Their instruction: "{voice_text}"

Respond ONLY in this exact JSON format:
{{
  "understood_task": "clear 1-sentence description of what they want",
  "task_type": "count|detect|watch|quality_check|track|general",
  "target_object": "what object/person/thing to focus on",
  "conditions": "specific conditions like color, direction, state",
  "alert_on": "what triggers an alert",
  "needs_reference_image": true,
  "reference_image_request": "Specific question asking them to show a reference image or sample of the target object"
}}"""

    raw = run_claude(prompt, timeout=25)
    return parse_json_response(raw)


def analyze_reference_image(image_b64: str, task: str) -> dict:
    """Step 2: Analyze reference image, check if task is doable, guide camera placement."""
    prompt = f"""You are an industrial vision AI. The operator gave this task: "{task}"
They just showed you a reference image (this is NOT a live feed - it's a sample/reference).

Analyze this image and respond ONLY in this exact JSON format:
{{
  "can_see_target": true or false,
  "target_description": "describe exactly what you see that matches the task",
  "doable": true or false,
  "confidence": 0.0 to 1.0,
  "issues": ["list any issues you see that could cause problems"],
  "camera_guidance": "specific advice on camera placement, angle, lighting, distance for best results",
  "adjustments_needed": ["list of adjustments user should make before starting"],
  "ready_to_start": true or false,
  "clarification_questions": ["any questions you need answered before starting"],
  "summary": "1-2 sentence summary of what you can do and any limitations"
}}"""

    raw = run_claude(prompt, image_b64=image_b64, timeout=45)
    return parse_json_response(raw)


def analyze_environment(image_b64: str, task: str) -> dict:
    """Step 2b: Analyze live environment frame to verify setup."""
    prompt = f"""Industrial vision AI setup check. Operator task: "{task}"

This is the current camera view of the work environment.

Respond ONLY in JSON:
{{
  "environment_ok": true or false,
  "target_visible": true or false,
  "lighting": "good|poor|ok",
  "camera_angle": "good|too_high|too_low|too_far|too_close|angled_wrong",
  "coverage": "full|partial|poor",
  "placement_advice": "specific instruction to improve camera position if needed",
  "background_issues": ["things that might cause false detections"],
  "ready": true or false,
  "message": "friendly message to operator about the setup"
}}"""

    raw = run_claude(prompt, image_b64=image_b64, timeout=45)
    return parse_json_response(raw)


# ─── LIVE MONITORING ────────────────────────────────────────────────────────

def analyze_live_frame(image_b64: str, task: str, task_config: dict) -> dict:
    """Live frame analysis during active monitoring."""
    system = """You are an industrial visual AI monitoring system running in real-time.
Be fast, precise, and action-focused. Always respond in valid JSON only."""

    conditions = task_config.get("conditions", "")
    alert_on = task_config.get("alert_on", "anomalies")
    target = task_config.get("target_object", "all")

    prompt = f"""Task: {task}
Target: {target}
Conditions: {conditions}
Alert when: {alert_on}

Analyze this live camera frame. Respond ONLY in JSON:
{{
  "status": "ok|warning|alert",
  "target_present": true or false,
  "count": number or null,
  "findings": ["brief specific observations"],
  "alert_reason": "reason if status is alert/warning, else null",
  "details": "1-2 sentence analysis",
  "confidence": 0.0-1.0
}}"""

    raw = run_claude(prompt, system=system, image_b64=image_b64, timeout=40)
    return parse_json_response(raw)


def process_voice_update(voice_text: str, current_task: str) -> dict:
    """Update task from new voice command during monitoring."""
    prompt = f"""Current monitoring task: "{current_task}"
New voice command from operator: "{voice_text}"

Update the task accordingly. Respond ONLY in JSON:
{{
  "new_task": "updated task description",
  "task_type": "count|detect|watch|quality_check|track|general",
  "target_object": "what to focus on",
  "conditions": "specific conditions",
  "alert_on": "what triggers an alert",
  "changed": true or false,
  "message": "confirm what changed in simple terms"
}}"""

    raw = run_claude(prompt, timeout=20)
    return parse_json_response(raw)
