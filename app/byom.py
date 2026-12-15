"""Async Bring-Your-Own-Model (BYOM) client supporting 4 API styles, stream=true/false, and custom User-Agent."""
from __future__ import annotations

import json
import re
import time
from typing import Any, AsyncIterator
from urllib.parse import urlparse
import uuid

import httpx

API_STYLES = ("openai_chat", "openai_responses", "anthropic_messages", "gemini_generate")
_OPENCODE_SESSION_ID = f"ses_{uuid.uuid4().hex}"

SONG_SYSTEM_PROMPT = (
    "You are an expert music producer and songwriter. "
    "Given the user's song brief, respond ONLY in this exact plain-text template (no JSON, no markdown code fences):\n"
    "TITLE: <short-kebab-case-title>\n"
    "BPM: <integer 60..180>\n"
    "DURATION: <integer 30..180>\n"
    "LANGUAGE: <vi|en|ja|zh>\n"
    "CAPTION: <one-line concise English style prompt with genre, BPM, instruments, vocal style, mood>\n"
    "LYRICS:\n"
    "[intro]\n"
    "<short intro cue>\n\n"
    "[verse 1]\n"
    "<line 1>\n"
    "<line 2>\n\n"
    "[chorus]\n"
    "<line 1>\n"
    "<line 2>\n\n"
    "[outro]\n"
    "<line 1>"
)


def validate_base_url(url: str) -> str:
    cleaned = (url or "").strip().rstrip("/")
    parsed = urlparse(cleaned)
    if parsed.scheme not in ("http", "https") or not parsed.netloc:
        raise ValueError(f"Base URL khong hop le (chi ho tro http/https): {url!r}")
    return cleaned


def normalize_base_url(url: str) -> str:
    cleaned = validate_base_url(url)
    parsed = urlparse(cleaned)
    path = parsed.path.rstrip("/")
    path = re.sub(r"/(?:chat/completions|completions|responses|messages)$", "", path)
    if not path or path in ("/zen", "/zen/go"):
        path = f"{path}/v1"
    return parsed._replace(path=path, query="", fragment="").geturl().rstrip("/")


def _trust_env_for_url(url: str) -> bool:
    host = (urlparse(url).hostname or "").lower()
    return host not in ("127.0.0.1", "localhost", "::1")


def build_headers(profile: dict, *, streaming: bool = False) -> dict[str, str]:
    style = profile.get("api_style", "openai_chat")
    api_key = str(profile.get("api_key") or "").strip()
    user_agent = str(profile.get("user_agent") or "").strip()
    headers: dict[str, str] = {
        "Content-Type": "application/json",
        "Accept": "text/event-stream" if streaming else "application/json",
    }
    if user_agent:
        headers["User-Agent"] = user_agent

    if style in ("openai_chat", "openai_responses"):
        if api_key:
            headers["Authorization"] = f"Bearer {api_key}"
    elif style == "anthropic_messages":
        if api_key:
            headers["x-api-key"] = api_key
        headers["anthropic-version"] = "2023-06-01"
    elif style == "gemini_generate":
        if api_key:
            headers["x-goog-api-key"] = api_key
    else:
        raise ValueError(f"Unsupported api_style: {style}")

    for k, v in (profile.get("extra_headers") or {}).items():
        ks = str(k).strip()
        if ks:
            headers[ks] = str(v)

    host = (urlparse(str(profile.get("base_url") or "")).hostname or "").lower()
    if host.endswith("opencode.ai"):
        lower_keys = {k.lower() for k in headers}
        if "x-opencode-session" not in lower_keys:
            headers["x-opencode-session"] = _OPENCODE_SESSION_ID
        if "x-opencode-request" not in lower_keys:
            headers["x-opencode-request"] = f"req_{uuid.uuid4().hex}"
        if "x-opencode-client" not in lower_keys:
            headers["x-opencode-client"] = "cli"
    return headers


def build_url(profile: dict, *, streaming: bool) -> str:
    override = str(profile.get("endpoint_path") or "").strip()
    style = profile.get("api_style", "openai_chat")
    model = str(profile.get("model") or "").strip()

    if override:
        if override.startswith(("http://", "https://")):
            url = validate_base_url(override)
            if style == "gemini_generate" and streaming and "alt=sse" not in url:
                sep = "&" if "?" in url else "?"
                url = f"{url}{sep}alt=sse"
            return url
        base = normalize_base_url(profile.get("base_url", ""))
        suffix = override if override.startswith("/") else f"/{override}"
        if style == "gemini_generate" and streaming and "alt=sse" not in suffix:
            sep = "&" if "?" in suffix else "?"
            suffix = f"{suffix}{sep}alt=sse"
        return f"{base}{suffix}"

    base = normalize_base_url(profile.get("base_url", ""))
    if style == "openai_chat":
        return f"{base}/chat/completions"
    if style == "openai_responses":
        return f"{base}/responses"
    if style == "anthropic_messages":
        return f"{base}/messages"
    if style == "gemini_generate":
        if not model:
            raise ValueError("Gemini profile can dien ten model")
        action = "streamGenerateContent?alt=sse" if streaming else "generateContent"
        return f"{base}/models/{model}:{action}"
    raise ValueError(f"Unsupported api_style: {style}")


def _is_reasoning_model(model: str) -> bool:
    return bool(re.match(r"^(?:o[134]|gpt-5|gpt-6)\b", model.strip().lower()))


def build_payload(profile: dict, system_prompt: str, user_prompt: str, *, streaming: bool) -> dict[str, Any]:
    style = profile.get("api_style", "openai_chat")
    model = str(profile.get("model") or "").strip()
    temperature = float(profile.get("temperature", 0.7))
    max_tokens = int(profile.get("max_tokens", 1200))

    if style == "openai_chat":
        return {
            "model": model,
            "messages": [
                {"role": "system", "content": system_prompt},
                {"role": "user", "content": user_prompt},
            ],
            "temperature": temperature,
            "max_tokens": max_tokens,
            "stream": streaming,
        }
    if style == "openai_responses":
        payload: dict[str, Any] = {
            "model": model,
            "instructions": system_prompt,
            "input": [{"type": "message", "role": "user", "content": user_prompt}],
            "store": False,
            "max_output_tokens": max_tokens,
            "stream": streaming,
        }
        if not _is_reasoning_model(model):
            payload["temperature"] = temperature
        return payload
    if style == "anthropic_messages":
        return {
            "model": model,
            "system": system_prompt,
            "messages": [{"role": "user", "content": user_prompt}],
            "temperature": temperature,
            "max_tokens": max_tokens,
            "stream": streaming,
        }
    if style == "gemini_generate":
        return {
            "systemInstruction": {"parts": [{"text": system_prompt}]},
            "contents": [{"role": "user", "parts": [{"text": user_prompt}]}],
            "generationConfig": {
                "temperature": temperature,
                "maxOutputTokens": max_tokens,
            },
        }
    raise ValueError(f"Unsupported api_style: {style}")


def extract_non_stream_text(style: str, data: dict[str, Any]) -> str:
    if style == "openai_chat":
        choices = data.get("choices") or []
        if choices:
            msg = choices[0].get("message") or {}
            content = msg.get("content")
            if isinstance(content, str):
                return content
            if isinstance(content, list):
                return "".join(p.get("text", "") for p in content if isinstance(p, dict))
        return ""

    if style == "openai_responses":
        if isinstance(data.get("output_text"), str) and data["output_text"]:
            return data["output_text"]
        parts: list[str] = []
        for item in data.get("output") or []:
            if not isinstance(item, dict):
                continue
            for c in item.get("content") or []:
                if isinstance(c, dict) and isinstance(c.get("text"), str):
                    parts.append(c["text"])
        return "".join(parts)

    if style == "anthropic_messages":
        parts = []
        for block in data.get("content") or []:
            if isinstance(block, dict) and block.get("type") == "text":
                parts.append(str(block.get("text", "")))
        return "".join(parts)

    if style == "gemini_generate":
        parts = []
        for cand in data.get("candidates") or []:
            content = cand.get("content") or {}
            for p in content.get("parts") or []:
                if isinstance(p, dict) and isinstance(p.get("text"), str):
                    parts.append(p["text"])
        return "".join(parts)

    return ""


def extract_sse_delta(style: str, event_name: str, payload: dict[str, Any]) -> str:
    if style == "openai_chat":
        choices = payload.get("choices") or []
        if choices:
            delta = choices[0].get("delta") or {}
            if isinstance(delta.get("content"), str):
                return delta["content"]
            msg = choices[0].get("message") or {}
            if isinstance(msg.get("content"), str):
                return msg["content"]
        return ""

    if style == "openai_responses":
        etype = payload.get("type") or event_name
        if etype == "response.output_text.delta":
            return str(payload.get("delta") or "")
        if isinstance(payload.get("delta"), str) and etype in ("", "response.output_text.delta"):
            return payload["delta"]
        return ""

    if style == "anthropic_messages":
        etype = payload.get("type") or event_name
        if etype == "content_block_delta":
            delta = payload.get("delta") or {}
            if delta.get("type") == "text_delta" or "text" in delta:
                return str(delta.get("text") or "")
        return ""

    if style == "gemini_generate":
        return extract_non_stream_text("gemini_generate", payload)

    return ""


async def stream_completion(
    profile: dict,
    system_prompt: str,
    user_prompt: str,
) -> AsyncIterator[str]:
    style = profile.get("api_style", "openai_chat")
    streaming = bool(profile.get("stream", True))
    url = build_url(profile, streaming=streaming)
    headers = build_headers(profile, streaming=streaming)
    body = build_payload(profile, system_prompt, user_prompt, streaming=streaming)
    timeout = httpx.Timeout(float(profile.get("timeout_sec", 60)))

    async with httpx.AsyncClient(timeout=timeout, follow_redirects=True, trust_env=_trust_env_for_url(url)) as client:
        if not streaming:
            resp = await client.post(url, headers=headers, json=body)
            if resp.status_code >= 400:
                raise RuntimeError(f"HTTP {resp.status_code}: {resp.text[:500]}")
            data = resp.json()
            text = extract_non_stream_text(style, data)
            if text:
                yield text
            return

        async with client.stream("POST", url, headers=headers, json=body) as resp:
            if resp.status_code >= 400:
                err_body = (await resp.aread()).decode("utf-8", "replace")
                raise RuntimeError(f"HTTP {resp.status_code}: {err_body[:500]}")

            content_type = resp.headers.get("content-type", "").lower()
            if "application/json" in content_type and "text/event-stream" not in content_type:
                raw = (await resp.aread()).decode("utf-8", "replace")
                text = extract_non_stream_text(style, json.loads(raw))
                if text:
                    yield text
                return

            cur_event = ""
            data_lines: list[str] = []
            async for line in resp.aiter_lines():
                if line == "":
                    if data_lines:
                        raw_data = "\n".join(data_lines).strip()
                        data_lines.clear()
                        if raw_data == "[DONE]":
                            cur_event = ""
                            continue
                        try:
                            parsed = json.loads(raw_data)
                        except json.JSONDecodeError:
                            cur_event = ""
                            continue
                        if isinstance(parsed, dict):
                            chunk = extract_sse_delta(style, cur_event, parsed)
                            if chunk:
                                yield chunk
                    cur_event = ""
                elif line.startswith(":"):
                    continue
                elif line.startswith("event:"):
                    cur_event = line[6:].strip()
                elif line.startswith("data:"):
                    data_lines.append(line[5:].lstrip())
            if data_lines:
                raw_data = "\n".join(data_lines).strip()
                if raw_data and raw_data != "[DONE]":
                    try:
                        parsed = json.loads(raw_data)
                        if isinstance(parsed, dict):
                            chunk = extract_sse_delta(style, cur_event, parsed)
                            if chunk:
                                yield chunk
                    except json.JSONDecodeError:
                        pass


async def test_connection(profile: dict) -> dict[str, Any]:
    t0 = time.perf_counter()
    req_url = build_url(profile, streaming=bool(profile.get("stream", True)))
    chunks: list[str] = []
    async for delta in stream_completion(profile, "Reply concisely.", "Reply with exactly: OK"):
        chunks.append(delta)
    elapsed_ms = round((time.perf_counter() - t0) * 1000)
    text = "".join(chunks).strip()
    return {
        "ok": True,
        "latency_ms": elapsed_ms,
        "preview": text[:200],
        "request_url": req_url,
        "api_style": profile.get("api_style"),
        "stream": bool(profile.get("stream", True)),
        "user_agent": profile.get("user_agent") or "(default httpx)",
    }


async def fetch_models(profile: dict) -> list[str]:
    base = normalize_base_url(profile.get("base_url", ""))
    models_url = f"{base}/models"
    headers = build_headers(profile, streaming=False)
    api_key = str(profile.get("api_key") or "").strip()
    if api_key and "Authorization" not in headers:
        headers["Authorization"] = f"Bearer {api_key}"
    timeout = httpx.Timeout(min(30.0, float(profile.get("timeout_sec", 30))))
    async with httpx.AsyncClient(timeout=timeout, follow_redirects=True, trust_env=_trust_env_for_url(base)) as client:
        resp = await client.get(models_url, headers=headers)
        if resp.status_code >= 400:
            raise RuntimeError(f"GET {models_url} -> HTTP {resp.status_code}: {resp.text[:400]}")
        data = resp.json()
    raw_items = data if isinstance(data, list) else (data.get("data") or data.get("models") or [])
    models: list[str] = []
    for item in raw_items:
        if isinstance(item, str):
            models.append(item.removeprefix("models/"))
        elif isinstance(item, dict):
            mid = item.get("id") or item.get("name")
            if mid:
                models.append(str(mid).removeprefix("models/"))
    return sorted(set(models))


def _unescape_json_fragment(text: str) -> str:
    return (
        text.replace("\\r\\n", "\n")
        .replace("\\n", "\n")
        .replace("\\t", "\t")
        .replace('\\"', '"')
        .replace("\\\\", "\\")
    )


def _clamp_int(val: Any, lo: int, hi: int, default: int) -> int:
    try:
        n = int(str(val).strip())
        return max(lo, min(hi, n))
    except Exception:
        return default


def parse_song_plan(raw_text: str, fallback_lang: str = "vi") -> dict[str, Any]:
    cleaned = raw_text.strip()
    fence = re.search(r"```(?:\w+)?\s*(.*?)\s*```", cleaned, flags=re.DOTALL)
    candidate = fence.group(1).strip() if fence else cleaned

    # 1) Plain-text TITLE / BPM / DURATION / LANGUAGE / CAPTION / LYRICS format
    if re.search(r"(?im)^LYRICS\s*:", candidate) or re.search(r"(?im)^CAPTION\s*:", candidate):
        parts = re.split(r"(?im)^LYRICS\s*:\s*\r?\n?", candidate, maxsplit=1)
        head = parts[0]
        lyrics_raw = parts[1] if len(parts) > 1 else ""
        meta: dict[str, str] = {}
        for key in ("TITLE", "BPM", "DURATION", "LANGUAGE", "CAPTION"):
            m = re.search(rf"(?im)^{key}\s*:\s*(.+)$", head)
            if m:
                meta[key.lower()] = m.group(1).strip()
        lyrics_clean = lyrics_raw.replace("\r\n", "\n").strip()
        if "\\n" in lyrics_clean and "\n" not in lyrics_clean:
            lyrics_clean = _unescape_json_fragment(lyrics_clean)
        return {
            "title": meta.get("title", ""),
            "caption": meta.get("caption", ""),
            "lyrics": lyrics_clean,
            "bpm": _clamp_int(meta.get("bpm"), 40, 240, 120),
            "duration": _clamp_int(meta.get("duration"), 10, 240, 60),
            "vocal_language": (meta.get("language") or fallback_lang).strip() or fallback_lang,
        }

    # 2) Valid JSON object
    start = candidate.find("{")
    end = candidate.rfind("}")
    if start != -1 and end > start:
        try:
            obj = json.loads(candidate[start : end + 1])
            if isinstance(obj, dict):
                lyr = str(obj.get("lyrics") or "").strip()
                if "\\n" in lyr:
                    lyr = _unescape_json_fragment(lyr)
                return {
                    "title": str(obj.get("title") or "").strip(),
                    "caption": str(obj.get("caption") or "").strip(),
                    "lyrics": lyr.replace("\r\n", "\n"),
                    "bpm": _clamp_int(obj.get("bpm"), 40, 240, 120),
                    "duration": _clamp_int(obj.get("duration"), 10, 240, 60),
                    "vocal_language": str(obj.get("vocal_language") or fallback_lang).strip() or fallback_lang,
                }
        except Exception:
            pass

    # 3) Truncated/partial JSON recovery (e.g. cut off before closing '}' or '"')
    if '"lyrics"' in candidate or '"caption"' in candidate:
        def _str_field(name: str) -> str:
            m = re.search(rf'"{name}"\s*:\s*"((?:\\.|[^"\\])*)(?:"|$)', candidate, flags=re.DOTALL)
            return _unescape_json_fragment(m.group(1)).strip() if m else ""

        def _num_field(name: str, lo: int, hi: int, default: int) -> int:
            m = re.search(rf'"{name}"\s*:\s*(\d+)', candidate)
            return _clamp_int(m.group(1) if m else None, lo, hi, default)

        return {
            "title": _str_field("title"),
            "caption": _str_field("caption"),
            "lyrics": _str_field("lyrics").replace("\r\n", "\n"),
            "bpm": _num_field("bpm", 40, 240, 120),
            "duration": _num_field("duration", 10, 240, 60),
            "vocal_language": _str_field("vocal_language") or fallback_lang,
        }

    # 4) Plain lyrics fallback
    plain = cleaned.replace("\r\n", "\n")
    if "\\n" in plain:
        plain = _unescape_json_fragment(plain)
    return {
        "title": "",
        "caption": "",
        "lyrics": plain,
        "bpm": 120,
        "duration": 60,
        "vocal_language": fallback_lang,
    }


async def stream_song_plan(profile: dict, brief: str, vocal_language: str = "vi") -> AsyncIterator[dict[str, Any]]:
    prompt = f"Language: {vocal_language}\nBrief:\n{brief.strip()}"
    run_profile = dict(profile)
    run_profile["max_tokens"] = max(2500, int(profile.get("max_tokens", 1200)))
    parts: list[str] = []
    async for delta in stream_completion(run_profile, SONG_SYSTEM_PROMPT, prompt):
        parts.append(delta)
        yield {"type": "delta", "text": delta}
    full = "".join(parts)
    yield {"type": "done", "raw": full, "plan": parse_song_plan(full, fallback_lang=vocal_language)}
