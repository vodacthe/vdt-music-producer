"""Headless CLI entrypoint for Music Studio Standalone."""
from __future__ import annotations

import argparse
import asyncio
import json
from pathlib import Path
import sys
from typing import Any

from app import bootstrap, byom, cli_config, config_store, engine
from app.vocal_controls import ARTIST_TAG


def _jprint(data: Any) -> None:
    print(json.dumps(data, ensure_ascii=False, indent=2), flush=True)


async def _cmd_compose(args: argparse.Namespace) -> int:
    cfg = config_store.load_config()
    pid = args.provider or cfg.get("active_provider_id")
    profile = config_store.get_provider(pid) if pid else None
    if profile is None or not str(profile.get("api_key") or "").strip():
        _jprint({
            "ok": False,
            "byom_configured": False,
            "error": "Chua cau hinh API key cho BYOM provider.",
            "hint": "Truyen --openCodeKey / --xingChiKey / --apiKey hoac tu viet lyrics/caption roi goi `cli.py generate`.",
        })
        return 1

    final_plan = None
    async for item in byom.stream_song_plan(profile, args.brief, args.language):
        if item["type"] == "delta":
            sys.stderr.write(item["text"])
            sys.stderr.flush()
        elif item["type"] == "done":
            final_plan = item["plan"]
    sys.stderr.write("\n")
    _jprint({"ok": True, "plan": final_plan})
    return 0


async def _cmd_generate(args: argparse.Namespace) -> int:
    cfg = config_store.load_config()
    lyrics_text = args.lyrics
    if args.lyrics_file:
        lyrics_text = Path(args.lyrics_file).read_text(encoding="utf-8")
    if not lyrics_text:
        lyrics_text = "[Instrumental]"

    job = {
        "title": args.title,
        "caption": args.caption,
        "lyrics": lyrics_text,
        "instrumental": bool(args.instrumental),
        "bpm": args.bpm,
        "duration": args.duration,
        "vocal_language": args.language,
        "seed": args.seed,
        "inference_steps": args.steps,
        "dit_config": args.dit,
        "lm_model": args.lm,
        "device": args.device,
        "guidance_scale": args.cfg,
        "shift": args.shift,
        "sampler_mode": args.sampler,
        "use_cot_caption": not args.no_cot_caption,
        "master_preset": args.master,
        "export_video": not args.no_video,
        "vocal_gender": args.gender,
        "vocal_tone": args.tone,
        "rap_speed": args.rap_speed,
        "vocal_clarity": args.clarity,
        "vocal_custom": args.vocal_custom,
        "pitch_semitones": args.pitch,
        "speed_factor": args.speed_factor,
    }
    track = None
    async for ev in engine.stream_generate(cfg["engine"], job):
        if ev["type"] == "log":
            print(ev["line"], file=sys.stderr, flush=True)
        elif ev["type"] == "done":
            track = ev["track"]
    _jprint({"ok": True, "track": track})
    return 0


def build_parser() -> argparse.ArgumentParser:
    root = argparse.ArgumentParser(description="Music Studio Headless CLI")
    sub = root.add_subparsers(dest="command", required=True)

    p_status = sub.add_parser("status", help="Show hardware, GPU/CPU auto profile, and config status")
    cli_config.add_config_args(p_status)

    p_cfg = sub.add_parser("config", help="Update config parameters (persists with --save-config or by default)")
    cli_config.add_config_args(p_cfg)

    p_lib = sub.add_parser("library", help="List generated tracks")
    p_lib.add_argument("--limit", type=int, default=20)
    cli_config.add_config_args(p_lib)

    p_comp = sub.add_parser("compose", help="Generate song plan via BYOM LLM")
    p_comp.add_argument("--brief", required=True)
    p_comp.add_argument("--language", default="vi")
    p_comp.add_argument("--provider", default=None)
    cli_config.add_config_args(p_comp)

    p_gen = sub.add_parser("generate", help="Generate music + studio master + karaoke MP4 headlessly")
    p_gen.add_argument("--title", default="ai-track")
    p_gen.add_argument("--caption", required=True)
    p_gen.add_argument("--lyrics", default="")
    p_gen.add_argument("--lyrics-file", default="")
    p_gen.add_argument("--instrumental", action="store_true")
    p_gen.add_argument("--bpm", type=int, default=94)
    p_gen.add_argument("--duration", type=int, default=60)
    p_gen.add_argument("--language", default="vi")
    p_gen.add_argument("--seed", type=int, default=-1)
    p_gen.add_argument("--dit", default=None)
    p_gen.add_argument("--lm", default=None)
    p_gen.add_argument("--steps", type=int, default=0)
    p_gen.add_argument("--cfg", type=float, default=None)
    p_gen.add_argument("--shift", type=float, default=None)
    p_gen.add_argument("--sampler", default="auto", choices=["auto", "heun", "euler"])
    p_gen.add_argument("--master", default="studio_smooth", choices=["studio_smooth", "warm_analog", "club_punch", "off"])
    p_gen.add_argument("--gender", default="male", choices=["male", "female", "duet", "auto"])
    p_gen.add_argument("--tone", default="warm_mid", choices=["deep_bass", "warm_mid", "bright_high", "aggressive", "playful", "auto"])
    p_gen.add_argument("--rap-speed", default="medium", choices=["slow", "medium", "fast", "double_time", "auto"])
    p_gen.add_argument("--clarity", default="studio_clear", choices=["studio_clear", "balanced", "raw_live"])
    p_gen.add_argument("--vocal-custom", default="")
    p_gen.add_argument("--pitch", type=float, default=0.0)
    p_gen.add_argument("--speed-factor", type=float, default=1.0)
    p_gen.add_argument("--no-cot-caption", action="store_true")
    p_gen.add_argument("--no-video", action="store_true")
    cli_config.add_config_args(p_gen)

    p_ret = sub.add_parser("retune", help="Master or retune an existing WAV/MP3")
    p_ret.add_argument("--folder", required=True)
    p_ret.add_argument("--file", required=True)
    p_ret.add_argument("--pitch", type=float, default=0.0)
    p_ret.add_argument("--speed-factor", type=float, default=1.0)
    p_ret.add_argument("--master", default="studio_smooth", choices=["studio_smooth", "warm_analog", "club_punch", "off"])
    cli_config.add_config_args(p_ret)

    p_tag = sub.add_parser("retag", help="Rewrite artist metadata on existing WAV/MP3/MP4 files")
    p_tag.add_argument("--folder", required=True)
    p_tag.add_argument("--file", default=None)
    p_tag.add_argument("--artist", default=ARTIST_TAG)
    cli_config.add_config_args(p_tag)

    p_kar = sub.add_parser("karaoke", help="Render karaoke MP4 for an existing track")
    p_kar.add_argument("--folder", required=True)
    p_kar.add_argument("--file", required=True)
    p_kar.add_argument("--lyrics", default=None)
    p_kar.add_argument("--title", default=None)
    p_kar.add_argument("--offset-ms", type=int, default=0)
    p_kar.add_argument("--lyrics-mode", choices=("matched", "transcribed"), default="matched")
    p_kar.add_argument("--no-whisper", action="store_true")
    cli_config.add_config_args(p_kar)

    p_srv = sub.add_parser("serve", help="Run headless FastAPI server without browser")
    p_srv.add_argument("--host", default="127.0.0.1")
    p_srv.add_argument("--port", type=int, default=7865)
    cli_config.add_config_args(p_srv)

    p_mcp = sub.add_parser("mcp", help="Run stdio MCP server")
    cli_config.add_config_args(p_mcp)
    return root


def main(argv: list[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    cli_config.apply_from_args(args, persist_default=(args.command == "config"))

    if args.command == "status":
        cfg = config_store.load_config()
        _jprint({
            "ok": True,
            "byom_configured": config_store.has_active_byom_key(cfg),
            "status": bootstrap.get_status(cfg["engine"]),
            "config": config_store.redact_config(cfg),
        })
        return 0

    if args.command == "config":
        cfg = config_store.load_config()
        _jprint({
            "ok": True,
            "byom_configured": config_store.has_active_byom_key(cfg),
            "config": config_store.redact_config(cfg),
        })
        return 0

    if args.command == "library":
        cfg = config_store.load_config()
        tracks = engine.list_tracks(cfg["engine"]["output_dir"])
        _jprint({
            "ok": True,
            "output_dir": cfg["engine"]["output_dir"],
            "tracks": tracks[: max(1, args.limit)],
        })
        return 0

    if args.command == "compose":
        return asyncio.run(_cmd_compose(args))

    if args.command == "generate":
        return asyncio.run(_cmd_generate(args))

    if args.command == "retune":
        cfg = config_store.load_config()
        out = engine.retune_track(
            cfg["engine"]["output_dir"],
            args.folder,
            args.file,
            pitch_semitones=args.pitch,
            speed_factor=args.speed_factor,
            master_preset=args.master,
        )
        folder_dir = Path(cfg["engine"]["output_dir"]) / args.folder
        _jprint({
            "ok": True,
            **out,
            "wav_path": str((folder_dir / out["wav"]).resolve()),
            "mp3_path": str((folder_dir / out["mp3"]).resolve()),
        })
        return 0

    if args.command == "retag":
        cfg = config_store.load_config()
        out = engine.retag_media_files(
            cfg["engine"]["output_dir"],
            args.folder,
            filename=args.file,
            artist=args.artist,
        )
        _jprint({"ok": True, **out})
        return 0

    if args.command == "karaoke":
        cfg = config_store.load_config()
        out = engine.render_track_karaoke(
            cfg["engine"]["output_dir"],
            args.folder,
            args.file,
            lyrics=args.lyrics,
            title=args.title,
            acestep_dir=cfg["engine"].get("acestep_dir"),
            use_whisper_align=not args.no_whisper,
            device=cfg["engine"].get("device", "auto"),
            sync_offset_ms=args.offset_ms,
            lyrics_mode=args.lyrics_mode,
        )
        folder_dir = Path(cfg["engine"]["output_dir"]) / args.folder
        _jprint({
            "ok": True,
            **out,
            "mp4_path": str((folder_dir / out["mp4"]).resolve()),
        })
        return 0

    if args.command == "serve":
        import uvicorn
        uvicorn.run("app.main:app", host=args.host, port=args.port, log_level="info")
        return 0

    if args.command == "mcp":
        from app.mcp_server import run_mcp_stdio
        run_mcp_stdio()
        return 0

    return 1


if __name__ == "__main__":
    raise SystemExit(main())
