"""FastAPI application for standalone Music Studio App (BYOM + ACE-Step 1.5)."""
from __future__ import annotations

import asyncio
import json
from pathlib import Path
import sys
from typing import Any, Literal

from fastapi import FastAPI, HTTPException
from fastapi.responses import FileResponse, StreamingResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, Field

from . import bootstrap, byom, config_store, engine


def _resolve_static_dir() -> Path:
    candidates = [Path(__file__).resolve().parent / "static"]
    if getattr(sys, "frozen", False):
        exe_dir = Path(sys.executable).resolve().parent
        candidates.extend([exe_dir / "app" / "static", Path(getattr(sys, "_MEIPASS", exe_dir)) / "app" / "static"])
    for c in candidates:
        if c.is_dir():
            return c
    return candidates[0]


STATIC_DIR = _resolve_static_dir()

app = FastAPI(title="Music Producer", version="1.0.1")
app.mount("/static", StaticFiles(directory=str(STATIC_DIR)), name="static")


class ProviderPayload(BaseModel):
    id: str | None = None
    name: str = Field(min_length=1, max_length=120)
    base_url: str = Field(min_length=8, max_length=500)
    endpoint_path: str = Field(default="", max_length=300)
    api_key: str | None = None
    clear_api_key: bool = False
    model: str = Field(default="", max_length=200)
    api_style: Literal["openai_chat", "openai_responses", "anthropic_messages", "gemini_generate"] = "openai_chat"
    stream: bool = True
    user_agent: str = Field(default="MusicStudioApp/1.0", max_length=400)
    extra_headers: dict[str, str] = Field(default_factory=dict)
    temperature: float = Field(default=0.7, ge=0.0, le=2.0)
    max_tokens: int = Field(default=1200, ge=32, le=32000)
    timeout_sec: int = Field(default=60, ge=5, le=600)


class EnginePatch(BaseModel):
    acestep_dir: str | None = None
    output_dir: str | None = None
    dit_config: str | None = None
    lm_model: str | None = None
    dtype: str | None = None
    device: Literal["auto", "cpu", "cuda"] | None = None
    offload_to_cpu: bool | None = None


class ComposeRequest(BaseModel):
    provider_id: str | None = None
    brief: str = Field(min_length=1, max_length=4000)
    vocal_language: str = Field(default="vi", max_length=16)


class GenerateRequest(BaseModel):
    title: str = Field(default="ai-track", max_length=120)
    caption: str = Field(min_length=1, max_length=1000)
    lyrics: str = Field(default="[Instrumental]", max_length=4096)
    instrumental: bool = False
    bpm: int = Field(default=120, ge=40, le=240)
    duration: int = Field(default=60, ge=10, le=240)
    vocal_language: str = Field(default="vi", max_length=16)
    seed: int = Field(default=-1, ge=-1, le=2147483647)
    inference_steps: int = Field(default=0, ge=0, le=100)
    lm_model: str | None = None
    dit_config: str | None = None
    device: Literal["auto", "cpu", "cuda"] | None = None
    guidance_scale: float | None = Field(default=None, ge=1.0, le=12.0)
    shift: float | None = Field(default=None, ge=1.0, le=5.0)
    sampler_mode: Literal["auto", "heun", "euler"] = "auto"
    use_cot_caption: bool = True
    master_preset: Literal["studio_smooth", "warm_analog", "club_punch", "off"] = "studio_smooth"
    export_video: bool = True
    vocal_gender: Literal["male", "female", "duet", "auto"] = "male"
    vocal_tone: Literal["deep_bass", "warm_mid", "bright_high", "aggressive", "playful", "auto"] = "warm_mid"
    rap_speed: Literal["slow", "medium", "fast", "double_time", "auto"] = "medium"
    vocal_clarity: Literal["studio_clear", "balanced", "raw_live"] = "studio_clear"
    vocal_custom: str = Field(default="", max_length=300)
    pitch_semitones: float = Field(default=0.0, ge=-6.0, le=6.0)
    speed_factor: float = Field(default=1.0, ge=0.75, le=1.35)


class RetuneRequest(BaseModel):
    folder: str = Field(min_length=1, max_length=200)
    filename: str = Field(min_length=1, max_length=200)
    pitch_semitones: float = Field(default=0.0, ge=-6.0, le=6.0)
    speed_factor: float = Field(default=1.0, ge=0.75, le=1.35)
    master_preset: Literal["studio_smooth", "warm_analog", "club_punch", "off"] = "studio_smooth"


class KaraokeRequest(BaseModel):
    folder: str = Field(min_length=1, max_length=200)
    filename: str = Field(min_length=1, max_length=200)
    lyrics: str | None = Field(default=None, max_length=4096)
    title: str | None = Field(default=None, max_length=120)
    sync_offset_ms: int = Field(default=0, ge=-1500, le=1500)
    lyrics_mode: Literal["matched", "transcribed"] = "matched"


def _sse(event: str, data: Any) -> str:
    return f"event: {event}\ndata: {json.dumps(data, ensure_ascii=False)}\n\n"


@app.get("/")
async def index():
    return FileResponse(STATIC_DIR / "index.html")


@app.get("/favicon.ico")
async def favicon():
    return FileResponse(STATIC_DIR / "favicon.ico", media_type="image/x-icon")


@app.get("/api/config")
async def get_config():
    return config_store.redact_config(config_store.load_config())


@app.put("/api/config/engine")
async def update_engine(patch: EnginePatch):
    updated = config_store.update_engine_config(patch.model_dump(exclude_none=True))
    return {"engine": updated}


@app.get("/api/providers")
async def list_providers():
    cfg = config_store.load_config()
    return {
        "active_provider_id": cfg.get("active_provider_id"),
        "providers": [config_store.redact_provider(p) for p in cfg.get("providers", [])],
    }


@app.post("/api/providers")
async def create_provider(payload: ProviderPayload):
    try:
        byom.validate_base_url(payload.base_url)
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    saved = config_store.upsert_provider(payload.model_dump())
    return {"provider": config_store.redact_provider(saved)}


@app.put("/api/providers/{provider_id}")
async def update_provider(provider_id: str, payload: ProviderPayload):
    if config_store.get_provider(provider_id) is None:
        raise HTTPException(status_code=404, detail="Provider not found")
    try:
        byom.validate_base_url(payload.base_url)
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    saved = config_store.upsert_provider(payload.model_dump(), provider_id=provider_id)
    return {"provider": config_store.redact_provider(saved)}


@app.delete("/api/providers/{provider_id}")
async def remove_provider(provider_id: str):
    if not config_store.delete_provider(provider_id):
        raise HTTPException(status_code=404, detail="Provider not found")
    return {"deleted": provider_id}


@app.post("/api/providers/{provider_id}/activate")
async def activate_provider(provider_id: str):
    if not config_store.set_active_provider(provider_id):
        raise HTTPException(status_code=404, detail="Provider not found")
    return {"active_provider_id": provider_id}


def _merge_draft_profile(payload: ProviderPayload) -> dict[str, Any]:
    data = payload.model_dump()
    if payload.id and not payload.clear_api_key and not (payload.api_key or "").strip():
        stored = config_store.get_provider(payload.id)
        if stored:
            data["api_key"] = stored.get("api_key", "")
    data["api_key"] = str(data.get("api_key") or "")
    return data


async def _run_test_profile(profile: dict[str, Any]) -> dict[str, Any]:
    req_url = None
    try:
        req_url = byom.build_url(profile, streaming=bool(profile.get("stream", True)))
        return await byom.test_connection(profile)
    except Exception as exc:
        return {
            "ok": False,
            "error": str(exc),
            "request_url": req_url,
            "api_style": profile.get("api_style"),
            "stream": bool(profile.get("stream", True)),
            "user_agent": profile.get("user_agent"),
        }


@app.post("/api/providers/test-draft")
async def test_provider_draft(payload: ProviderPayload):
    return await _run_test_profile(_merge_draft_profile(payload))


@app.post("/api/providers/models-draft")
async def fetch_provider_models_draft(payload: ProviderPayload):
    profile = _merge_draft_profile(payload)
    try:
        models = await byom.fetch_models(profile)
        return {"ok": True, "models": models}
    except Exception as exc:
        return {"ok": False, "error": str(exc), "models": []}


@app.post("/api/providers/{provider_id}/test")
async def test_provider(provider_id: str):
    profile = config_store.get_provider(provider_id)
    if profile is None:
        raise HTTPException(status_code=404, detail="Provider not found")
    return await _run_test_profile(profile)


@app.post("/api/providers/{provider_id}/models")
async def fetch_provider_models(provider_id: str):
    profile = config_store.get_provider(provider_id)
    if profile is None:
        raise HTTPException(status_code=404, detail="Provider not found")
    try:
        models = await byom.fetch_models(profile)
        return {"ok": True, "models": models}
    except Exception as exc:
        return {"ok": False, "error": str(exc), "models": []}


@app.post("/api/byom/compose")
async def compose_with_byom(req: ComposeRequest):
    cfg = config_store.load_config()
    pid = req.provider_id or cfg.get("active_provider_id")
    profile = config_store.get_provider(pid) if pid else None
    if profile is None:
        raise HTTPException(status_code=404, detail="Chua chon hoac khong tim thay BYOM provider")

    async def gen():
        try:
            async for item in byom.stream_song_plan(profile, req.brief, req.vocal_language):
                if item["type"] == "delta":
                    yield _sse("delta", {"text": item["text"]})
                elif item["type"] == "done":
                    yield _sse("done", {"plan": item["plan"], "raw": item["raw"]})
        except Exception as exc:
            yield _sse("error", {"error": str(exc)})

    return StreamingResponse(gen(), media_type="text/event-stream")


@app.get("/api/setup/status")
async def setup_status():
    cfg = config_store.load_config()
    return bootstrap.get_status(cfg["engine"])


@app.post("/api/setup/install")
async def setup_install():
    cfg = config_store.load_config()

    async def gen():
        try:
            async for line in bootstrap.stream_install_engine(cfg["engine"]):
                yield _sse("log", {"line": line})
            yield _sse("done", {"status": bootstrap.get_status(cfg["engine"])})
        except Exception as exc:
            yield _sse("error", {"error": str(exc)})

    return StreamingResponse(gen(), media_type="text/event-stream")


@app.post("/api/generate")
async def generate_track(req: GenerateRequest):
    cfg = config_store.load_config()

    async def gen():
        try:
            async for item in engine.stream_generate(cfg["engine"], req.model_dump()):
                if item["type"] == "log":
                    yield _sse("log", {"line": item["line"]})
                elif item["type"] == "done":
                    yield _sse("done", {"track": item["track"]})
        except Exception as exc:
            yield _sse("error", {"error": str(exc)})

    return StreamingResponse(gen(), media_type="text/event-stream")


@app.get("/api/library")
async def get_library():
    cfg = config_store.load_config()
    out_dir = cfg["engine"]["output_dir"]
    return {"output_dir": out_dir, "tracks": engine.list_tracks(out_dir)}


@app.post("/api/audio/retune")
async def retune_audio(req: RetuneRequest):
    cfg = config_store.load_config()
    out_dir = cfg["engine"]["output_dir"]
    try:
        res = await asyncio.to_thread(
            engine.retune_track,
            out_dir,
            req.folder,
            req.filename,
            req.pitch_semitones,
            req.speed_factor,
            req.master_preset,
        )
        return {"ok": True, **res}
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    except FileNotFoundError as exc:
        raise HTTPException(status_code=404, detail="File not found") from exc


@app.post("/api/audio/karaoke")
async def export_karaoke_video(req: KaraokeRequest):
    cfg = config_store.load_config()
    out_dir = cfg["engine"]["output_dir"]
    acestep_dir = cfg["engine"].get("acestep_dir")
    device = cfg["engine"].get("device", "auto")
    try:
        res = await asyncio.to_thread(
            engine.render_track_karaoke,
            out_dir,
            req.folder,
            req.filename,
            req.lyrics,
            req.title,
            acestep_dir,
            True,
            device,
            req.sync_offset_ms,
            req.lyrics_mode,
        )
        return {"ok": True, **res}
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    except FileNotFoundError as exc:
        raise HTTPException(status_code=404, detail="File not found") from exc


@app.get("/api/audio/{folder}/{filename}")
async def serve_audio(folder: str, filename: str):
    cfg = config_store.load_config()
    out_dir = cfg["engine"]["output_dir"]
    try:
        path = engine.resolve_track_file(out_dir, folder, filename)
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    except FileNotFoundError as exc:
        raise HTTPException(status_code=404, detail="File not found") from exc

    media_types = {
        ".mp3": "audio/mpeg",
        ".wav": "audio/wav",
        ".mp4": "video/mp4",
        ".txt": "text/plain; charset=utf-8",
        ".lrc": "text/plain; charset=utf-8",
        ".json": "application/json",
    }
    return FileResponse(path, media_type=media_types.get(path.suffix.lower(), "application/octet-stream"))
