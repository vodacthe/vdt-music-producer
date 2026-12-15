"""ACE-Step 1.5 async process runner and audio library scanner."""
from __future__ import annotations

import asyncio
import json
from pathlib import Path
import sys
import tempfile
from typing import Any, AsyncIterator
from urllib.parse import quote

import imageio_ffmpeg

from .bootstrap import detect_gpu, find_acestep_python, recommended_profile
from .karaoke import render_karaoke_mp4
from .vocal_controls import (
    ARTIST_TAG,
    DEFAULT_ARTIST,
    apply_rubberband_wav,
    apply_studio_mastering,
    build_media_metadata,
    build_styled_caption,
    encode_mp3,
    tag_media_file,
    tag_wav_metadata,
)


def _resolve_worker_path() -> Path:
    cands = [Path(__file__).resolve().parent / "acestep_worker.py"]
    if getattr(sys, "frozen", False):
        exe_dir = Path(sys.executable).resolve().parent
        cands.extend([exe_dir / "app" / "acestep_worker.py", Path(getattr(sys, "_MEIPASS", exe_dir)) / "app" / "acestep_worker.py"])
    return next((p for p in cands if p.is_file()), cands[0])


WORKER_PATH = _resolve_worker_path()
_GEN_LOCK = asyncio.Lock()


def _safe_segment(seg: str) -> bool:
    return bool(seg) and seg not in (".", "..") and "/" not in seg and "\\" not in seg and "\x00" not in seg


def resolve_track_file(output_dir: str | Path, folder: str, filename: str) -> Path:
    if not (_safe_segment(folder) and _safe_segment(filename)):
        raise ValueError("Invalid folder or filename")
    root = Path(output_dir).resolve()
    target = (root / folder / filename).resolve()
    if not target.is_relative_to(root):
        raise ValueError("Path escapes output directory")
    if not target.is_file():
        raise FileNotFoundError(filename)
    return target


def list_tracks(output_dir: str | Path) -> list[dict[str, Any]]:
    root = Path(output_dir)
    if not root.is_dir():
        return []
    entries = sorted(
        (p for p in root.iterdir() if p.is_dir()),
        key=lambda p: p.stat().st_mtime,
        reverse=True,
    )
    tracks: list[dict[str, Any]] = []
    for folder in entries:
        audio_files = [
            f for f in sorted(folder.iterdir())
            if f.is_file() and f.suffix.lower() in (".mp3", ".wav", ".mp4", ".mid", ".txt", ".lrc", ".json")
        ]
        if not any(f.suffix.lower() in (".mp3", ".wav") for f in audio_files):
            continue
        meta: dict[str, Any] = {}
        meta_path = folder / "meta.json"
        if meta_path.is_file():
            try:
                meta = json.loads(meta_path.read_text(encoding="utf-8"))
            except Exception:
                pass
        lyrics_preview = ""
        lyr_path = folder / "lyrics.txt"
        if lyr_path.is_file():
            try:
                lyrics_preview = lyr_path.read_text(encoding="utf-8")[:400]
            except Exception:
                pass

        files_info = []
        primary_audio = None
        for f in audio_files:
            url = f"/api/audio/{quote(folder.name)}/{quote(f.name)}"
            files_info.append({"name": f.name, "ext": f.suffix.lower(), "size_bytes": f.stat().st_size, "url": url})
            if f.suffix.lower() == ".mp3" and primary_audio is None:
                primary_audio = url
        if primary_audio is None:
            wav_item = next((fi for fi in files_info if fi["ext"] == ".wav"), None)
            primary_audio = wav_item["url"] if wav_item else None

        tracks.append({
            "folder": folder.name,
            "title": meta.get("title") or folder.name,
            "created_at": folder.stat().st_mtime,
            "primary_audio_url": primary_audio,
            "files": files_info,
            "meta": meta,
            "lyrics_preview": lyrics_preview,
        })
    return tracks


async def stream_generate(engine_cfg: dict, job: dict[str, Any]) -> AsyncIterator[dict[str, Any]]:
    acestep_dir = Path(engine_cfg.get("acestep_dir") or "").resolve()
    py = find_acestep_python(acestep_dir)
    if py is None or not (acestep_dir / "acestep" / "inference.py").is_file():
        raise RuntimeError("ACE-Step 1.5 chua duoc cai dat. Hay mo tab He thong & Cai dat va bam Auto-Install.")

    device = str(job.get("device") or engine_cfg.get("device") or "auto").lower()
    if device == "cpu":
        gpu_hint = False
    elif device == "cuda":
        gpu_hint = True
    else:
        gpu_hint = detect_gpu()["vendor"] != "cpu"
    rec = recommended_profile(gpu_hint)

    raw_dit = str(job.get("dit_config") or engine_cfg.get("dit_config") or "auto")
    dit_config = rec["dit_config"] if raw_dit == "auto" else raw_dit
    raw_lm = str(job.get("lm_model") or engine_cfg.get("lm_model") or "auto")
    lm_model = rec["lm_model"] if raw_lm == "auto" else raw_lm

    instrumental = bool(job.get("instrumental", False))
    vocal_gender = str(job.get("vocal_gender") or "male")
    vocal_tone = str(job.get("vocal_tone") or "warm_mid")
    rap_speed = str(job.get("rap_speed") or "medium")
    vocal_clarity = str(job.get("vocal_clarity") or "studio_clear")
    vocal_custom = str(job.get("vocal_custom") or "")
    styled_caption = build_styled_caption(
        str(job.get("caption") or ""),
        vocal_gender=vocal_gender,
        vocal_tone=vocal_tone,
        rap_speed=rap_speed,
        vocal_clarity=vocal_clarity,
        vocal_custom=vocal_custom,
        instrumental=instrumental,
    )

    is_turbo = "turbo" in dit_config
    raw_steps = int(job.get("inference_steps") or 0)
    steps_val = raw_steps if raw_steps > 0 else (8 if is_turbo else 36)
    raw_sampler = str(job.get("sampler_mode") or "auto").lower()
    sampler_val = ("euler" if is_turbo else "heun") if raw_sampler == "auto" else raw_sampler
    spec = {
        "acestep_dir": str(acestep_dir),
        "output_dir": str(engine_cfg.get("output_dir") or (Path.home() / "Music" / "Antigravity")),
        "dit_config": dit_config,
        "lm_model": lm_model,
        "dtype": engine_cfg.get("dtype", "bfloat16"),
        "device": device,
        "offload_to_cpu": engine_cfg.get("offload_to_cpu", True),
        "title": job.get("title") or "track",
        "caption": styled_caption,
        "lyrics": job.get("lyrics") or "[Instrumental]",
        "instrumental": instrumental,
        "bpm": int(job.get("bpm") or 120),
        "duration": int(job.get("duration") or 60),
        "vocal_language": job.get("vocal_language") or "vi",
        "seed": int(job.get("seed") if job.get("seed") is not None else -1),
        "inference_steps": steps_val,
        "guidance_scale": float(job.get("guidance_scale") if job.get("guidance_scale") is not None else (1.0 if is_turbo else 4.5)),
        "shift": float(job.get("shift") if job.get("shift") is not None else (3.0 if is_turbo else 2.0)),
        "sampler_mode": sampler_val,
        "velocity_ema_factor": 0.0 if is_turbo else 0.1,
        "velocity_norm_threshold": 0.0 if is_turbo else 2.0,
        "use_adg": not is_turbo,
        "use_cot_caption": bool(job.get("use_cot_caption", True)),
        "master_preset": str(job.get("master_preset") or "studio_smooth"),
        "export_video": bool(job.get("export_video", True)),
        "vocal_gender": vocal_gender,
        "vocal_tone": vocal_tone,
        "rap_speed": rap_speed,
        "vocal_clarity": vocal_clarity,
        "vocal_custom": vocal_custom,
        "pitch_semitones": float(job.get("pitch_semitones") or 0.0),
        "speed_factor": float(job.get("speed_factor") or 1.0),
    }

    async with _GEN_LOCK:
        handle = tempfile.NamedTemporaryFile(mode="w", suffix=".json", encoding="utf-8", delete=False)
        spec_path = Path(handle.name)
        handle.write(json.dumps(spec, ensure_ascii=False))
        handle.close()

        result_payload: dict[str, Any] | None = None
        try:
            proc = await asyncio.create_subprocess_exec(
                str(py), str(WORKER_PATH), str(spec_path),
                cwd=str(acestep_dir),
                stdout=asyncio.subprocess.PIPE,
                stderr=asyncio.subprocess.STDOUT,
            )
            assert proc.stdout is not None
            while True:
                raw = await proc.stdout.readline()
                if not raw:
                    break
                line = raw.decode("utf-8", "replace").rstrip("\r\n")
                if line.startswith("RESULT_JSON:"):
                    result_payload = json.loads(line[len("RESULT_JSON:") :])
                else:
                    yield {"type": "log", "line": line}
            rc = await proc.wait()
            if rc != 0 or result_payload is None:
                raise RuntimeError(f"ACE-Step worker exited with code {rc}")
        finally:
            spec_path.unlink(missing_ok=True)

        folder = result_payload["folder"]
        result_payload["mp3_url"] = f"/api/audio/{quote(folder)}/{quote(result_payload['mp3'])}"
        result_payload["wav_url"] = f"/api/audio/{quote(folder)}/{quote(result_payload['wav'])}"
        result_payload["lyrics_url"] = f"/api/audio/{quote(folder)}/{quote(result_payload['lyrics'])}"
        if result_payload.get("mp4"):
            result_payload["mp4_url"] = f"/api/audio/{quote(folder)}/{quote(result_payload['mp4'])}"
        yield {"type": "done", "track": result_payload}


def _strip_variant_suffix(stem: str) -> str:
    if "-m" in stem:
        tail = stem.split("-m")[-1]
        if tail.split("-")[0] in ("studio_smooth", "warm_analog", "club_punch", "off"):
            stem = stem.rsplit("-m", 1)[0]
    if "-p" in stem and "-s" in stem.split("-p")[-1]:
        stem = stem.rsplit("-p", 1)[0]
    return stem


def retag_media_files(
    output_dir: str | Path,
    folder: str,
    filename: str | None = None,
    artist: str = ARTIST_TAG,
) -> dict[str, Any]:
    root = Path(output_dir).resolve()
    if filename:
        targets = [resolve_track_file(output_dir, folder, filename)]
    else:
        if not _safe_segment(folder):
            raise ValueError("Invalid folder")
        folder_dir = (root / folder).resolve()
        if not folder_dir.is_relative_to(root) or not folder_dir.is_dir():
            raise FileNotFoundError(folder)
        targets = sorted(
            f for f in folder_dir.iterdir()
            if f.is_file() and f.suffix.lower() in (".wav", ".mp3", ".mp4")
        )
    folder_dir = (root / folder).resolve() if not filename else None
    meta: dict[str, Any] = {}
    if targets:
        meta_path = targets[0].parent / "meta.json"
        if meta_path.is_file():
            try:
                meta = json.loads(meta_path.read_text(encoding="utf-8"))
            except Exception:
                pass
    lyr_txt = ""
    if targets:
        lyr_path = targets[0].parent / "lyrics.txt"
        if lyr_path.is_file():
            try:
                lyr_txt = lyr_path.read_text(encoding="utf-8")
            except Exception:
                pass

    ffmpeg = imageio_ffmpeg.get_ffmpeg_exe()
    tagged: list[str] = []
    for f in targets:
        media_meta = build_media_metadata(
            title=str(meta.get("title") or f.stem),
            artist=artist,
            album=str(meta.get("album") or artist),
            caption=str(meta.get("caption") or ""),
            bpm=meta.get("bpm"),
            vocal_language=str(meta.get("vocal_language") or ""),
            genre=str(meta.get("genre") or ""),
            lyrics=lyr_txt,
        )
        tag_media_file(ffmpeg, f, artist=artist, metadata=media_meta)
        tagged.append(f.name)
    return {"folder": folder, "artist": artist, "tagged": tagged}


def retune_track(
    output_dir: str | Path,
    folder: str,
    filename: str,
    pitch_semitones: float = 0.0,
    speed_factor: float = 1.0,
    master_preset: str = "off",
) -> dict[str, str]:
    src = resolve_track_file(output_dir, folder, filename)
    if src.suffix.lower() not in (".wav", ".mp3"):
        raise ValueError("Chỉ hỗ trợ chỉnh pitch/tốc độ/master cho file .wav hoặc .mp3")

    need_rubberband = abs(pitch_semitones) > 0.01 or abs(speed_factor - 1.0) > 0.005
    need_master = master_preset != "off"
    if not need_rubberband and not need_master:
        raise ValueError("Chưa chọn thay đổi pitch, tốc độ hoặc preset mastering")

    base_stem = _strip_variant_suffix(src.stem)
    tags: list[str] = []
    if need_rubberband:
        p_tag = f"{pitch_semitones:+.1f}".replace(".", "_")
        s_tag = f"{speed_factor:.2f}".replace(".", "_")
        tags.append(f"p{p_tag}-s{s_tag}")
    if need_master:
        tags.append(f"m{master_preset}")
    variant = f"{base_stem}-{'-'.join(tags)}"

    meta: dict[str, Any] = {}
    meta_path = src.parent / "meta.json"
    if meta_path.is_file():
        try:
            meta = json.loads(meta_path.read_text(encoding="utf-8"))
        except Exception:
            pass
    lyr_txt = ""
    lyr_path = src.parent / "lyrics.txt"
    if lyr_path.is_file():
        try:
            lyr_txt = lyr_path.read_text(encoding="utf-8")
        except Exception:
            pass

    media_meta = build_media_metadata(
        title=str(meta.get("title") or base_stem),
        artist=str(meta.get("artist") or DEFAULT_ARTIST),
        album=str(meta.get("album") or DEFAULT_ARTIST),
        caption=str(meta.get("caption") or ""),
        bpm=meta.get("bpm"),
        vocal_language=str(meta.get("vocal_language") or ""),
        genre=str(meta.get("genre") or ""),
        lyrics=lyr_txt,
        comment=f"{DEFAULT_ARTIST} | master={master_preset} | pitch={pitch_semitones:+.1f}st | speed={speed_factor:.2f}x",
    )

    ffmpeg = imageio_ffmpeg.get_ffmpeg_exe()
    wav_out = src.parent / f"{variant}.wav"
    mp3_out = src.parent / f"{variant}.mp3"
    n = 2
    while wav_out.exists() or mp3_out.exists():
        wav_out = src.parent / f"{variant}-{n}.wav"
        mp3_out = src.parent / f"{variant}-{n}.mp3"
        n += 1

    if need_rubberband and need_master:
        tmp_rb = src.parent / f".{variant}.rb.tmp.wav"
        try:
            apply_rubberband_wav(ffmpeg, src, tmp_rb, pitch_semitones=pitch_semitones, speed_factor=speed_factor)
            apply_studio_mastering(ffmpeg, tmp_rb, wav_out, preset=master_preset, metadata=media_meta)
        finally:
            tmp_rb.unlink(missing_ok=True)
    elif need_master:
        apply_studio_mastering(ffmpeg, src, wav_out, preset=master_preset, metadata=media_meta)
    else:
        apply_rubberband_wav(ffmpeg, src, wav_out, pitch_semitones=pitch_semitones, speed_factor=speed_factor)
        tag_wav_metadata(ffmpeg, wav_out, media_meta)

    encode_mp3(ffmpeg, wav_out, mp3_out, metadata=media_meta)
    return {
        "folder": folder,
        "wav": wav_out.name,
        "mp3": mp3_out.name,
        "wav_url": f"/api/audio/{quote(folder)}/{quote(wav_out.name)}",
        "mp3_url": f"/api/audio/{quote(folder)}/{quote(mp3_out.name)}",
    }


def render_track_karaoke(
    output_dir: str | Path,
    folder: str,
    filename: str,
    lyrics: str | None = None,
    title: str | None = None,
    acestep_dir: str | Path | None = None,
    use_whisper_align: bool = True,
    device: str = "auto",
    sync_offset_ms: int = 0,
    lyrics_mode: str = "matched",
) -> dict[str, Any]:
    src = resolve_track_file(output_dir, folder, filename)
    if src.suffix.lower() not in (".wav", ".mp3"):
        raise ValueError("Chỉ hỗ trợ xuất video karaoke từ file .wav hoặc .mp3")

    meta: dict[str, Any] = {}
    meta_path = src.parent / "meta.json"
    if meta_path.is_file():
        try:
            meta = json.loads(meta_path.read_text(encoding="utf-8"))
        except Exception:
            pass

    lyric_text = lyrics
    if lyric_text is None or not lyric_text.strip():
        lyr_path = src.parent / "lyrics.txt"
        if lyr_path.is_file():
            lyric_text = lyr_path.read_text(encoding="utf-8")
        else:
            lyric_text = ""

    track_title = (title or "").strip() or str(meta.get("title") or src.stem)
    vocal_language = str(meta.get("vocal_language") or "vi")
    sub_parts = []
    if meta.get("bpm"):
        sub_parts.append(f"{meta['bpm']} BPM")
    if meta.get("dit_config"):
        sub_parts.append(str(meta["dit_config"]))
    if meta.get("master_preset"):
        sub_parts.append(str(meta["master_preset"]))
    subtitle = " · ".join(sub_parts)

    media_meta = build_media_metadata(
        title=track_title,
        artist=str(meta.get("artist") or DEFAULT_ARTIST),
        album=str(meta.get("album") or DEFAULT_ARTIST),
        caption=str(meta.get("caption") or ""),
        bpm=meta.get("bpm"),
        vocal_language=vocal_language,
        genre=str(meta.get("genre") or ""),
        lyrics=lyric_text,
        comment=subtitle or f"{DEFAULT_ARTIST} Karaoke",
    )

    ffmpeg = imageio_ffmpeg.get_ffmpeg_exe()
    mp4_out = src.parent / f"{src.stem}-karaoke.mp4"
    align_info: dict[str, Any] = {}
    render_karaoke_mp4(
        ffmpeg,
        src,
        mp4_out,
        lyrics=lyric_text,
        title=track_title,
        subtitle=subtitle,
        vocal_language=vocal_language,
        acestep_dir=Path(acestep_dir).resolve() if acestep_dir else None,
        use_whisper_align=use_whisper_align,
        align_info=align_info,
        device=device,
        model_name="auto",
        metadata=media_meta,
        sync_offset_ms=sync_offset_ms,
        lyrics_mode=lyrics_mode,
    )
    out: dict[str, Any] = {
        "folder": folder,
        "mp4": mp4_out.name,
        "mp4_url": f"/api/audio/{quote(folder)}/{quote(mp4_out.name)}",
        "alignment": str(align_info.get("engine") or "heuristic"),
        "aligned_lines": int(align_info.get("aligned_lines") or 0),
        "total_lines": int(align_info.get("total_lines") or 0),
        "skipped_lines": int(align_info.get("skipped_lines") or 0),
        "sync_offset_ms": int(align_info.get("sync_offset_ms") or 0),
    }
    if align_info.get("lrc"):
        lrc_name = str(align_info["lrc"])
        out["lrc"] = lrc_name
        out["lrc_url"] = f"/api/audio/{quote(folder)}/{quote(lrc_name)}"
    return out
