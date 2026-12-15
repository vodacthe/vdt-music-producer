"""Stdio MCP server exposing Music Studio capabilities to external AI Agents (Antigravity, Claude, Codex)."""
from __future__ import annotations

import argparse
import asyncio
from pathlib import Path
import sys
from typing import Any

try:
    from mcp.server.mcpserver import MCPServer
except ImportError:
    from mcp.server.fastmcp import FastMCP as MCPServer

_APP_ROOT = str(Path(__file__).resolve().parent.parent)
if _APP_ROOT not in sys.path:
    sys.path.insert(0, _APP_ROOT)

from app import bootstrap, byom, cli_config, config_store, engine  # noqa: E402

mcp = MCPServer("music-studio-app")


@mcp.tool()
def studio_status() -> dict[str, Any]:
    """Check GPU/CPU hardware detection, ACE-Step 1.5 readiness, BYOM status, and direct agent capability."""
    cfg = config_store.load_config()
    st = bootstrap.get_status(cfg["engine"])
    byom_ok = config_store.has_active_byom_key(cfg)
    return {
        "ok": True,
        "byom_configured": byom_ok,
        "agent_direct_mode_ready": bool(st.get("acestep_present") and st.get("acestep_python")),
        "status": st,
        "config": config_store.redact_config(cfg),
    }


@mcp.tool()
def studio_configure(
    opencode_key: str | None = None,
    xingchi_key: str | None = None,
    api_key: str | None = None,
    base_url: str | None = None,
    model: str | None = None,
    api_style: str | None = None,
    stream: bool | None = None,
    user_agent: str | None = None,
    active_provider: str | None = None,
    output_dir: str | None = None,
    acestep_dir: str | None = None,
    dit_config: str | None = None,
    lm_model: str | None = None,
    dtype: str | None = None,
    device: str | None = None,
    offload_to_cpu: bool | None = None,
    persist: bool = True,
) -> dict[str, Any]:
    """Configure Music Studio BYOM or engine settings programmatically (returns redacted config only)."""
    ov: dict[str, Any] = {}
    local_map = {
        "opencode_key": opencode_key,
        "xingchi_key": xingchi_key,
        "api_key": api_key,
        "base_url": base_url,
        "model": model,
        "api_style": api_style,
        "stream": stream,
        "user_agent": user_agent,
        "active_provider": active_provider,
        "output_dir": output_dir,
        "acestep_dir": acestep_dir,
        "dit_config": dit_config,
        "lm_model": lm_model,
        "dtype": dtype,
        "device": device,
        "offload_to_cpu": offload_to_cpu,
    }
    for k, v in local_map.items():
        if v is not None:
            ov[k] = v
    cfg = config_store.apply_cli_overrides(ov, persist=persist)
    return {
        "ok": True,
        "persisted": bool(persist),
        "byom_configured": config_store.has_active_byom_key(cfg),
        "config": config_store.redact_config(cfg),
    }


@mcp.tool()
async def studio_compose_lyrics(
    brief: str,
    vocal_language: str = "vi",
    provider_id: str | None = None,
) -> dict[str, Any]:
    """Use Studio's configured BYOM LLM to draft title/caption/lyrics, or return a direct-agent hint if no key exists."""
    cfg = config_store.load_config()
    pid = provider_id or cfg.get("active_provider_id")
    profile = config_store.get_provider(pid) if pid else None
    if profile is None or not str(profile.get("api_key") or "").strip():
        return {
            "ok": False,
            "byom_configured": False,
            "hint": (
                "No BYOM API key is configured in Music Studio. "
                "As the calling AI Agent (e.g. Antigravity), write the song title, style caption, "
                "and structured lyrics ([intro]/[verse]/[chorus]/[outro]) yourself and call `studio_generate_song` directly."
            ),
        }
    plan = None
    async for item in byom.stream_song_plan(profile, brief, vocal_language):
        if item["type"] == "done":
            plan = item["plan"]
    return {"ok": True, "byom_configured": True, "plan": plan}


@mcp.tool()
async def studio_generate_song(
    title: str,
    caption: str,
    lyrics: str = "[Instrumental]",
    instrumental: bool = False,
    bpm: int = 94,
    duration: int = 60,
    vocal_language: str = "vi",
    dit_config: str = "auto",
    lm_model: str = "auto",
    device: str = "auto",
    inference_steps: int = 0,
    guidance_scale: float | None = None,
    shift: float | None = None,
    sampler_mode: str = "auto",
    use_cot_caption: bool = True,
    master_preset: str = "studio_smooth",
    vocal_gender: str = "male",
    vocal_tone: str = "warm_mid",
    rap_speed: str = "medium",
    vocal_clarity: str = "studio_clear",
    vocal_custom: str = "",
    pitch_semitones: float = 0.0,
    speed_factor: float = 1.0,
    seed: int = -1,
    export_video: bool = True,
) -> dict[str, Any]:
    """Generate a full mastered song (WAV + MP3) and optional karaoke MP4 directly; requires NO BYOM key."""
    cfg = config_store.load_config()
    job = {
        "title": title,
        "caption": caption,
        "lyrics": lyrics,
        "instrumental": instrumental,
        "bpm": bpm,
        "duration": duration,
        "vocal_language": vocal_language,
        "dit_config": dit_config,
        "lm_model": lm_model,
        "device": device,
        "inference_steps": inference_steps,
        "guidance_scale": guidance_scale,
        "shift": shift,
        "sampler_mode": sampler_mode,
        "use_cot_caption": use_cot_caption,
        "master_preset": master_preset,
        "vocal_gender": vocal_gender,
        "vocal_tone": vocal_tone,
        "rap_speed": rap_speed,
        "vocal_clarity": vocal_clarity,
        "vocal_custom": vocal_custom,
        "pitch_semitones": pitch_semitones,
        "speed_factor": speed_factor,
        "seed": seed,
        "export_video": export_video,
    }
    track: dict[str, Any] | None = None
    logs: list[str] = []
    async for ev in engine.stream_generate(cfg["engine"], job):
        if ev["type"] == "log":
            line = ev["line"]
            logs.append(line)
            print(line, file=sys.stderr, flush=True)
        elif ev["type"] == "done":
            track = ev["track"]
    if track is None:
        return {"ok": False, "error": "Worker returned no track output", "logs": logs[-20:]}

    track_dir = Path(track["dir"])
    return {
        "ok": True,
        "folder": track["folder"],
        "dir": str(track_dir.resolve()),
        "wav_path": str((track_dir / track["wav"]).resolve()),
        "mp3_path": str((track_dir / track["mp3"]).resolve()),
        "mp4_path": str((track_dir / track["mp4"]).resolve()) if track.get("mp4") else None,
        "lyrics_path": str((track_dir / track["lyrics"]).resolve()),
        "meta": track.get("meta", {}),
    }


@mcp.tool()
async def studio_retune_master(
    folder: str,
    filename: str,
    pitch_semitones: float = 0.0,
    speed_factor: float = 1.0,
    master_preset: str = "studio_smooth",
) -> dict[str, Any]:
    """Apply instant studio mastering (studio_smooth/warm_analog/club_punch) and/or pitch/speed retune."""
    cfg = config_store.load_config()
    out_dir = cfg["engine"]["output_dir"]
    res = await asyncio.to_thread(
        engine.retune_track,
        out_dir,
        folder,
        filename,
        pitch_semitones,
        speed_factor,
        master_preset,
    )
    folder_dir = Path(out_dir) / folder
    return {
        "ok": True,
        **res,
        "wav_path": str((folder_dir / res["wav"]).resolve()),
        "mp3_path": str((folder_dir / res["mp3"]).resolve()),
    }


@mcp.tool()
async def studio_export_karaoke(
    folder: str,
    filename: str,
    lyrics: str | None = None,
    title: str | None = None,
    use_whisper_align: bool = True,
    sync_offset_ms: int = 0,
    lyrics_mode: str = "matched",
) -> dict[str, Any]:
    """Render a vocal-synced karaoke MP4 video for an existing WAV/MP3 track."""
    cfg = config_store.load_config()
    out_dir = cfg["engine"]["output_dir"]
    acestep_dir = cfg["engine"].get("acestep_dir")
    device = cfg["engine"].get("device", "auto")
    res = await asyncio.to_thread(
        engine.render_track_karaoke,
        out_dir,
        folder,
        filename,
        lyrics,
        title,
        acestep_dir,
        use_whisper_align,
        device,
        sync_offset_ms,
        lyrics_mode,
    )
    folder_dir = Path(out_dir) / folder
    return {
        "ok": True,
        **res,
        "mp4_path": str((folder_dir / res["mp4"]).resolve()),
    }


@mcp.tool()
def studio_list_tracks(limit: int = 20) -> dict[str, Any]:
    """List exported music/video tracks in Music Studio's output directory."""
    cfg = config_store.load_config()
    out_dir = cfg["engine"]["output_dir"]
    tracks = engine.list_tracks(out_dir)
    return {
        "ok": True,
        "output_dir": out_dir,
        "count": len(tracks),
        "tracks": tracks[: max(1, min(limit, 100))],
    }


def run_mcp_stdio(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(add_help=False)
    cli_config.add_config_args(parser)
    args, _ = parser.parse_known_args(argv)
    cli_config.apply_from_args(args, persist_default=False)
    mcp.run()


if __name__ == "__main__":
    run_mcp_stdio()
