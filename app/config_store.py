"""Atomic JSON configuration store for BYOM providers and ACE-Step 1.5 engine settings."""
from __future__ import annotations

import copy
import json
import os
from pathlib import Path
import re
import sys
import threading
import uuid

APP_ROOT = Path(sys.executable).resolve().parent if getattr(sys, "frozen", False) else Path(__file__).resolve().parent.parent
DEFAULT_CONFIG_PATH = APP_ROOT / "data" / "config.json"

_LOCK = threading.Lock()
_RUNTIME_OVERRIDES: dict | None = None
_RUNTIME_ENV_KEY = "MUSIC_STUDIO_RUNTIME_OVERRIDES"


def _config_path() -> Path:
    override = os.environ.get("MUSIC_STUDIO_CONFIG_PATH")
    return Path(override) if override else DEFAULT_CONFIG_PATH


def _default_acestep_dir() -> str:
    env_dir = os.environ.get("MUSIC_STUDIO_ACESTEP_DIR")
    if env_dir:
        return env_dir
    sibling = APP_ROOT.parent / "ACE-Step-1.5"
    return str(sibling)


def _default_output_dir() -> str:
    env_dir = os.environ.get("MUSIC_STUDIO_OUTPUT_DIR")
    if env_dir:
        return env_dir
    return str(Path.home().resolve() / "Music" / "Antigravity")


def default_config() -> dict:
    return {
        "active_provider_id": "xingchi-responses",
        "providers": [
            {
                "id": "xingchi-responses",
                "name": "XingChiAPI (Responses API)",
                "base_url": "https://api.xingchiapi.com/v1",
                "endpoint_path": "",
                "api_key": "",
                "model": "gpt-6.3-astra",
                "api_style": "openai_responses",
                "stream": True,
                "user_agent": "opencode/2.0.22",
                "extra_headers": {},
                "temperature": 0.7,
                "max_tokens": 1200,
                "timeout_sec": 60,
            },
            {
                "id": "xingchi-anthropic",
                "name": "XingChiAPI (Claude / Anthropic)",
                "base_url": "https://api.xingchiapi.com/v1",
                "endpoint_path": "",
                "api_key": "",
                "model": "claude-sonnet-4-5",
                "api_style": "anthropic_messages",
                "stream": True,
                "user_agent": "opencode/2.0.22",
                "extra_headers": {},
                "temperature": 0.7,
                "max_tokens": 1200,
                "timeout_sec": 60,
            },
            {
                "id": "opencode-go-chat",
                "name": "OpenCode Go (Chat)",
                "base_url": "https://opencode.ai/zen/go/v1",
                "endpoint_path": "",
                "api_key": "",
                "model": "deepseek-v4.1-flash",
                "api_style": "openai_chat",
                "stream": True,
                "user_agent": "opencode/2.0.22",
                "extra_headers": {},
                "temperature": 0.7,
                "max_tokens": 1200,
                "timeout_sec": 60,
            },
            {
                "id": "opencode-go-anthropic",
                "name": "OpenCode Go (Anthropic Messages)",
                "base_url": "https://opencode.ai/zen/go/v1",
                "endpoint_path": "",
                "api_key": "",
                "model": "claude-haiku-5-5",
                "api_style": "anthropic_messages",
                "stream": True,
                "user_agent": "opencode/2.0.22",
                "extra_headers": {},
                "temperature": 0.7,
                "max_tokens": 1200,
                "timeout_sec": 60,
            },
            {
                "id": "opencode-go-responses",
                "name": "OpenCode Go (Responses)",
                "base_url": "https://opencode.ai/zen/go/v1",
                "endpoint_path": "",
                "api_key": "",
                "model": "gpt-6-luna",
                "api_style": "openai_responses",
                "stream": False,
                "user_agent": "opencode/2.0.22",
                "extra_headers": {},
                "temperature": 0.7,
                "max_tokens": 1200,
                "timeout_sec": 60,
            },
            {
                "id": "local-openai",
                "name": "Local LM Studio / Ollama",
                "base_url": "http://127.0.0.1:1234/v1",
                "endpoint_path": "",
                "api_key": "lm-studio",
                "model": "local-model",
                "api_style": "openai_chat",
                "stream": True,
                "user_agent": "MusicStudioApp/1.0",
                "extra_headers": {},
                "temperature": 0.7,
                "max_tokens": 1200,
                "timeout_sec": 60,
            },
        ],
        "engine": {
            "acestep_dir": _default_acestep_dir(),
            "output_dir": _default_output_dir(),
            "dit_config": "acestep-v15-turbo",
            "lm_model": "acestep-5Hz-lm-1.7B",
            "dtype": "bfloat16",
            "device": "auto",
            "offload_to_cpu": True,
        },
    }


def _slugify(name: str) -> str:
    slug = re.sub(r"[^a-z0-9]+", "-", name.lower()).strip("-")
    return slug or f"model-{uuid.uuid4().hex[:6]}"


def _mask_key(key: str) -> str:
    if not key:
        return ""
    if len(key) <= 8:
        return "****"
    return f"{key[:4]}...{key[-4:]}"


def redact_provider(provider: dict) -> dict:
    item = copy.deepcopy(provider)
    raw = str(item.pop("api_key", "") or "")
    item["has_api_key"] = bool(raw)
    item["api_key_preview"] = _mask_key(raw)
    return item


def redact_config(cfg: dict) -> dict:
    return {
        "active_provider_id": cfg.get("active_provider_id"),
        "providers": [redact_provider(p) for p in cfg.get("providers", [])],
        "engine": copy.deepcopy(cfg.get("engine", {})),
    }


def load_config() -> dict:
    with _LOCK:
        path = _config_path()
        if not path.is_file():
            cfg = default_config()
            _write_unlocked(path, cfg)
            return cfg
        data = json.loads(path.read_text(encoding="utf-8"))
        base = default_config()
        if "providers" not in data or not isinstance(data["providers"], list):
            data["providers"] = base["providers"]
        if "engine" not in data or not isinstance(data["engine"], dict):
            data["engine"] = base["engine"]
        else:
            for k, v in base["engine"].items():
                data["engine"].setdefault(k, v)
        if not data.get("active_provider_id") and data["providers"]:
            data["active_provider_id"] = data["providers"][0]["id"]
        migrated = False
        url_fixes = {
            "https://api.xingchi.ai/v1": "https://api.xingchiapi.com/v1",
            "https://api.opencode.ai/v1": "https://opencode.ai/zen/go/v1",
            "https://opencode.ai/zen/v1": "https://opencode.ai/zen/go/v1",
            "https://opencode.ai/zen/go": "https://opencode.ai/zen/go/v1",
        }
        for p in data["providers"]:
            old_u = str(p.get("base_url") or "").strip().rstrip("/")
            if old_u in url_fixes:
                p["base_url"] = url_fixes[old_u]
                migrated = True
        if migrated:
            _write_unlocked(path, data)
        effective = _merge_runtime_overrides(data)
        return effective


def _get_runtime_overrides() -> dict | None:
    if _RUNTIME_OVERRIDES is not None:
        return copy.deepcopy(_RUNTIME_OVERRIDES)
    raw = os.environ.get(_RUNTIME_ENV_KEY)
    if raw:
        try:
            parsed = json.loads(raw)
            if isinstance(parsed, dict):
                return parsed
        except Exception:
            pass
    return None


def _apply_overrides_to_dict(cfg: dict, overrides: dict) -> dict:
    if not overrides:
        return cfg
    providers = cfg.setdefault("providers", [])

    def _find(pid: str) -> dict | None:
        return next((p for p in providers if p.get("id") == pid), None)

    explicit_active = overrides.get("active_provider")
    opencode_ids = ("opencode-go-chat", "opencode-go-anthropic", "opencode-go-responses")
    xingchi_ids = ("xingchi-responses", "xingchi-anthropic")

    if "opencode_key" in overrides:
        key_val = str(overrides["opencode_key"] or "")
        for pid in opencode_ids:
            p = _find(pid)
            if p is not None:
                p["api_key"] = key_val
        if key_val and not explicit_active and _find("opencode-go-chat") is not None:
            cfg["active_provider_id"] = "opencode-go-chat"

    if "xingchi_key" in overrides:
        key_val = str(overrides["xingchi_key"] or "")
        for pid in xingchi_ids:
            p = _find(pid)
            if p is not None:
                p["api_key"] = key_val
        if key_val and not explicit_active and _find("xingchi-responses") is not None:
            cfg["active_provider_id"] = "xingchi-responses"

    byom_fields = (
        "api_key", "base_url", "endpoint_path", "model", "api_style",
        "stream", "user_agent", "extra_headers", "temperature", "max_tokens", "timeout_sec",
    )
    has_generic_byom = "base_url" in overrides or "api_key" in overrides
    if has_generic_byom:
        target = _find("cli-byom")
        if target is None:
            target = {
                "id": "cli-byom",
                "name": "CLI BYOM Provider",
                "base_url": str(overrides.get("base_url") or "https://opencode.ai/zen/go/v1").strip().rstrip("/"),
                "endpoint_path": "",
                "api_key": "",
                "model": "",
                "api_style": "openai_chat",
                "stream": True,
                "user_agent": "opencode/2.0.22",
                "extra_headers": {},
                "temperature": 0.7,
                "max_tokens": 1200,
                "timeout_sec": 60,
            }
            providers.append(target)
        for f in byom_fields:
            if f in overrides and overrides[f] is not None:
                val = overrides[f]
                target[f] = str(val).strip().rstrip("/") if f == "base_url" else val
        if not explicit_active:
            cfg["active_provider_id"] = target["id"]
    else:
        if explicit_active and _find(str(explicit_active)) is not None:
            cfg["active_provider_id"] = str(explicit_active)
        active = _find(str(cfg.get("active_provider_id") or ""))
        if active is not None:
            for f in byom_fields:
                if f in overrides and overrides[f] is not None:
                    val = overrides[f]
                    active[f] = str(val).strip().rstrip("/") if f == "base_url" else val

    if explicit_active and _find(str(explicit_active)) is not None:
        cfg["active_provider_id"] = str(explicit_active)

    eng = cfg.setdefault("engine", default_config()["engine"])
    for key in ("acestep_dir", "output_dir", "dit_config", "lm_model", "dtype", "device"):
        if key in overrides and overrides[key] is not None:
            eng[key] = str(overrides[key]).strip()
    if "offload_to_cpu" in overrides and overrides["offload_to_cpu"] is not None:
        eng["offload_to_cpu"] = bool(overrides["offload_to_cpu"])
    return cfg


def _merge_runtime_overrides(cfg: dict) -> dict:
    ov = _get_runtime_overrides()
    if not ov:
        return cfg
    return _apply_overrides_to_dict(copy.deepcopy(cfg), ov)


def clear_runtime_overrides() -> None:
    global _RUNTIME_OVERRIDES
    with _LOCK:
        _RUNTIME_OVERRIDES = None
        os.environ.pop(_RUNTIME_ENV_KEY, None)


def apply_cli_overrides(overrides: dict, persist: bool = False) -> dict:
    global _RUNTIME_OVERRIDES
    clean = dict(overrides or {})
    if persist:
        with _LOCK:
            path = _config_path()
            cfg = json.loads(path.read_text(encoding="utf-8")) if path.is_file() else default_config()
            _apply_overrides_to_dict(cfg, clean)
            _write_unlocked(path, cfg)
            _RUNTIME_OVERRIDES = None
            os.environ.pop(_RUNTIME_ENV_KEY, None)
            return copy.deepcopy(cfg)
    with _LOCK:
        _RUNTIME_OVERRIDES = clean
        if clean:
            os.environ[_RUNTIME_ENV_KEY] = json.dumps(clean, ensure_ascii=False)
        else:
            os.environ.pop(_RUNTIME_ENV_KEY, None)
    return load_config()


def has_active_byom_key(cfg: dict | None = None) -> bool:
    data = cfg if cfg is not None else load_config()
    pid = data.get("active_provider_id")
    for p in data.get("providers", []):
        if p.get("id") == pid:
            return bool(str(p.get("api_key") or "").strip())
    return False


def _write_unlocked(path: Path, cfg: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(".tmp")
    tmp.write_text(json.dumps(cfg, ensure_ascii=False, indent=2), encoding="utf-8")
    os.replace(tmp, path)


def save_config(cfg: dict) -> dict:
    with _LOCK:
        _write_unlocked(_config_path(), cfg)
        return copy.deepcopy(cfg)


def get_provider(provider_id: str) -> dict | None:
    cfg = load_config()
    for p in cfg["providers"]:
        if p["id"] == provider_id:
            return p
    return None


def upsert_provider(payload: dict, provider_id: str | None = None) -> dict:
    with _LOCK:
        path = _config_path()
        cfg = json.loads(path.read_text(encoding="utf-8")) if path.is_file() else default_config()
        providers = cfg.setdefault("providers", [])
        target_id = provider_id or payload.get("id") or _slugify(payload.get("name", "provider"))
        existing_idx = next((i for i, p in enumerate(providers) if p["id"] == target_id), None)

        if existing_idx is None and provider_id is None:
            base_slug = target_id
            n = 2
            existing_ids = {p["id"] for p in providers}
            while target_id in existing_ids:
                target_id = f"{base_slug}-{n}"
                n += 1

        old = providers[existing_idx] if existing_idx is not None else {}
        clear_key = bool(payload.get("clear_api_key"))
        incoming_key = payload.get("api_key")
        if clear_key:
            final_key = ""
        elif incoming_key is not None and str(incoming_key) != "":
            final_key = str(incoming_key)
        else:
            final_key = str(old.get("api_key", "") or "")

        record = {
            "id": target_id,
            "name": str(payload.get("name", old.get("name", target_id))).strip() or target_id,
            "base_url": str(payload.get("base_url", old.get("base_url", ""))).strip().rstrip("/"),
            "endpoint_path": str(payload.get("endpoint_path", old.get("endpoint_path", ""))).strip(),
            "api_key": final_key,
            "model": str(payload.get("model", old.get("model", ""))).strip(),
            "api_style": str(payload.get("api_style", old.get("api_style", "openai_chat"))),
            "stream": bool(payload.get("stream", old.get("stream", True))),
            "user_agent": str(payload.get("user_agent", old.get("user_agent", "MusicStudioApp/1.0"))),
            "extra_headers": dict(payload.get("extra_headers", old.get("extra_headers", {})) or {}),
            "temperature": float(payload.get("temperature", old.get("temperature", 0.7))),
            "max_tokens": int(payload.get("max_tokens", old.get("max_tokens", 1200))),
            "timeout_sec": int(payload.get("timeout_sec", old.get("timeout_sec", 60))),
        }

        if existing_idx is not None:
            providers[existing_idx] = record
        else:
            providers.append(record)
        if not cfg.get("active_provider_id"):
            cfg["active_provider_id"] = target_id

        _write_unlocked(path, cfg)
        return record


def delete_provider(provider_id: str) -> bool:
    with _LOCK:
        path = _config_path()
        if not path.is_file():
            return False
        cfg = json.loads(path.read_text(encoding="utf-8"))
        before = len(cfg.get("providers", []))
        cfg["providers"] = [p for p in cfg.get("providers", []) if p["id"] != provider_id]
        if len(cfg["providers"]) == before:
            return False
        if cfg.get("active_provider_id") == provider_id:
            cfg["active_provider_id"] = cfg["providers"][0]["id"] if cfg["providers"] else None
        _write_unlocked(path, cfg)
        return True


def set_active_provider(provider_id: str) -> bool:
    with _LOCK:
        path = _config_path()
        cfg = json.loads(path.read_text(encoding="utf-8")) if path.is_file() else default_config()
        if not any(p["id"] == provider_id for p in cfg.get("providers", [])):
            return False
        cfg["active_provider_id"] = provider_id
        _write_unlocked(path, cfg)
        return True


def update_engine_config(patch: dict) -> dict:
    with _LOCK:
        path = _config_path()
        cfg = json.loads(path.read_text(encoding="utf-8")) if path.is_file() else default_config()
        eng = cfg.setdefault("engine", default_config()["engine"])
        for key in ("acestep_dir", "output_dir", "dit_config", "lm_model", "dtype", "device"):
            if key in patch and patch[key] is not None:
                eng[key] = str(patch[key]).strip()
        if "offload_to_cpu" in patch and patch["offload_to_cpu"] is not None:
            eng["offload_to_cpu"] = bool(patch["offload_to_cpu"])
        _write_unlocked(path, cfg)
        return copy.deepcopy(eng)
