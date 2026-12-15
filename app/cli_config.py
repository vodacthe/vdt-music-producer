"""CLI argument definitions and runtime override helpers for headless/MCP modes."""
from __future__ import annotations

import argparse
import json
import os
from typing import Any

from . import config_store


def _parse_bool(val: str | bool | None) -> bool | None:
    if val is None or isinstance(val, bool):
        return val
    low = str(val).strip().lower()
    if low in ("1", "true", "yes", "on"):
        return True
    if low in ("0", "false", "no", "off"):
        return False
    raise ValueError(f"Invalid boolean value: {val}")


def add_config_args(parser: argparse.ArgumentParser) -> None:
    parser.add_argument("--openCodeKey", "--opencode-key", dest="opencode_key", default=None, help="Set OpenCode Go API key (pass '' to clear)")
    parser.add_argument("--xingChiKey", "--xingchi-key", dest="xingchi_key", default=None, help="Set XingChiAPI key (pass '' to clear)")
    parser.add_argument("--apiKey", "--api-key", dest="api_key", default=None, help="Set generic/active BYOM API key")
    parser.add_argument("--baseUrl", "--base-url", dest="base_url", default=None, help="Set BYOM base URL")
    parser.add_argument("--endpointPath", "--endpoint-path", dest="endpoint_path", default=None, help="Override endpoint path")
    parser.add_argument("--model", dest="model", default=None, help="Set BYOM model ID")
    parser.add_argument(
        "--apiStyle", "--api-style", dest="api_style", default=None,
        choices=["openai_chat", "openai_responses", "anthropic_messages", "gemini_generate"],
        help="Set BYOM API response style",
    )
    parser.add_argument("--stream", dest="stream", default=None, help="Set BYOM stream mode (true/false)")
    parser.add_argument("--userAgent", "--user-agent", dest="user_agent", default=None, help="Set HTTP User-Agent header")
    parser.add_argument("--extraHeaders", "--extra-headers", dest="extra_headers", default=None, help="JSON object of extra headers")
    parser.add_argument("--activeProvider", "--active-provider", dest="active_provider", default=None, help="Select active BYOM provider profile ID")
    parser.add_argument("--outputDir", "--output-dir", dest="output_dir", default=None, help="Audio/video output directory")
    parser.add_argument("--acestepDir", "--acestep-dir", dest="acestep_dir", default=None, help="ACE-Step 1.5 installation directory")
    parser.add_argument("--ditConfig", "--dit-config", dest="dit_config", default=None, help="DiT model config (auto, acestep-v15-sft, acestep-v15-turbo, ...)")
    parser.add_argument("--lmModel", "--lm-model", dest="lm_model", default=None, help="5Hz LM model (auto, acestep-5Hz-lm-1.7B, acestep-5Hz-lm-0.6B, ...)")
    parser.add_argument("--dtype", dest="dtype", default=None, choices=["bfloat16", "float16", "float32"], help="Precision dtype")
    parser.add_argument("--device", dest="device", default=None, choices=["auto", "cpu", "cuda"], help="Execution device (auto, cpu, cuda)")
    parser.add_argument("--offloadToCpu", "--offload-to-cpu", dest="offload_to_cpu", default=None, help="Offload stages to CPU RAM (true/false)")
    parser.add_argument("--configPath", "--config-path", dest="config_path", default=None, help="Custom config.json path")
    parser.add_argument("--saveConfig", "--save-config", dest="save_config", action="store_true", help="Persist CLI parameters into config.json")


def extract_overrides(args: argparse.Namespace) -> dict[str, Any]:
    cfg_path = getattr(args, "config_path", None)
    if cfg_path:
        os.environ["MUSIC_STUDIO_CONFIG_PATH"] = str(cfg_path)

    ov: dict[str, Any] = {}
    simple_keys = (
        "opencode_key", "xingchi_key", "api_key", "base_url", "endpoint_path",
        "model", "api_style", "user_agent", "active_provider",
        "output_dir", "acestep_dir", "dit_config", "lm_model", "dtype", "device",
    )
    for k in simple_keys:
        val = getattr(args, k, None)
        if val is not None:
            ov[k] = val

    stream_val = getattr(args, "stream", None)
    if stream_val is not None:
        ov["stream"] = _parse_bool(stream_val)

    offload_val = getattr(args, "offload_to_cpu", None)
    if offload_val is not None:
        ov["offload_to_cpu"] = _parse_bool(offload_val)

    extra_raw = getattr(args, "extra_headers", None)
    if extra_raw is not None:
        parsed = json.loads(extra_raw) if isinstance(extra_raw, str) else extra_raw
        if not isinstance(parsed, dict):
            raise ValueError("--extraHeaders must be a JSON object")
        ov["extra_headers"] = parsed

    return ov


def apply_from_args(args: argparse.Namespace, persist_default: bool = False) -> dict[str, Any]:
    ov = extract_overrides(args)
    persist = bool(getattr(args, "save_config", False) or persist_default)
    if ov:
        config_store.apply_cli_overrides(ov, persist=persist)
    return ov


if __name__ == "__main__":
    p = argparse.ArgumentParser(add_help=False)
    add_config_args(p)
    ns, _ = p.parse_known_args()
    ov = apply_from_args(ns, persist_default=False)
    print(json.dumps({
        "config_path": os.environ.get("MUSIC_STUDIO_CONFIG_PATH", ""),
        "runtime_overrides": "" if getattr(ns, "save_config", False) else (json.dumps(ov, ensure_ascii=False) if ov else ""),
    }, ensure_ascii=False))
