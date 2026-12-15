"""Karaoke sing-along MP4 renderer using FFmpeg libass + showwaves."""
from __future__ import annotations

import importlib.util
import json
import os
from pathlib import Path
import re
import subprocess
import sys
import tempfile
from typing import Any

import numpy as np

from .bootstrap import find_acestep_python
from .vocal_controls import build_media_metadata, metadata_ffmpeg_args


def _resolve_align_worker() -> Path:
    cands = [Path(__file__).resolve().parent / "align_worker.py"]
    if getattr(sys, "frozen", False):
        exe_dir = Path(sys.executable).resolve().parent
        cands.extend([exe_dir / "app" / "align_worker.py", Path(getattr(sys, "_MEIPASS", exe_dir)) / "app" / "align_worker.py"])
    return next((p for p in cands if p.is_file()), cands[0])


ALIGN_WORKER_PATH = _resolve_align_worker()
_SECTION_RE = re.compile(r"^\s*\[([^\]]+)\]\s*$")
_DEFAULT_FONT = "Segoe UI" if os.name == "nt" else "DejaVu Sans"


def _ass_escape(text: str) -> str:
    return (
        text.replace("\\", "\\\\")
        .replace("{", r"\{")
        .replace("}", r"\}")
        .replace("\r", "")
        .replace("\n", " ")
    )


def _fmt_ass_time(sec: float) -> str:
    sec = max(0.0, float(sec))
    cs_total = round(sec * 100)
    h, rem = divmod(cs_total, 360000)
    m, rem = divmod(rem, 6000)
    s, cs = divmod(rem, 100)
    return f"{h}:{m:02d}:{s:02d}.{cs:02d}"


def _fmt_lrc_time(sec: float) -> str:
    sec = max(0.0, float(sec))
    cs_total = round(sec * 100)
    m, rem = divmod(cs_total, 6000)
    s, cs = divmod(rem, 100)
    return f"{m:02d}:{s:02d}.{cs:02d}"


def parse_lyric_lines(lyrics: str) -> tuple[list[dict[str, Any]], bool]:
    lines: list[dict[str, Any]] = []
    current_section = ""
    pending_pause = False
    saw_intro_tag = False

    for raw in (lyrics or "").splitlines():
        stripped = raw.strip()
        if not stripped:
            if lines:
                pending_pause = True
            continue
        match = _SECTION_RE.match(stripped)
        if match:
            tag = match.group(1).strip().upper()
            current_section = tag
            if tag == "INTRO" and not lines:
                saw_intro_tag = True
            if lines:
                pending_pause = True
            continue
        lines.append({
            "text": stripped,
            "section": current_section,
            "pause_before": pending_pause,
        })
        pending_pause = False

    has_empty_intro = saw_intro_tag and bool(lines) and lines[0]["section"] != "INTRO"
    return lines, has_empty_intro


def detect_audio_window(ffmpeg: str, audio_path: Path) -> tuple[float, float, float]:
    res = subprocess.run(
        [
            ffmpeg, "-v", "error", "-i", str(audio_path),
            "-ac", "1", "-ar", "16000", "-f", "s16le", "-",
        ],
        capture_output=True,
        check=True,
    )
    if not res.stdout:
        return 1.0, 0.2, 0.8

    samples = np.frombuffer(res.stdout, dtype=np.int16).astype(np.float32) / 32768.0
    total_duration = max(1.0, len(samples) / 16000.0)
    frame_len = 800  # 50 ms @ 16 kHz
    usable = (len(samples) // frame_len) * frame_len
    if usable <= 0:
        return total_duration, min(0.5, total_duration * 0.1), max(0.6, total_duration * 0.9)

    frames = samples[:usable].reshape(-1, frame_len)
    rms = np.sqrt(np.mean(frames * frames, axis=1))
    peak = float(np.max(rms)) if len(rms) else 0.0
    if peak <= 1e-4:
        return total_duration, 0.5, max(0.8, total_duration - 0.5)

    onset_idx = next((i for i, v in enumerate(rms) if v >= max(0.03, 0.18 * peak)), 0)
    offset_idx = next((i for i in range(len(rms) - 1, -1, -1) if rms[i] >= max(0.02, 0.12 * peak)), len(rms) - 1)
    onset = onset_idx * 0.05
    offset = (offset_idx + 1) * 0.05

    active_start = min(max(0.5, onset), min(total_duration * 0.18, 6.0))
    min_end = min(total_duration, active_start + max(0.5, total_duration * 0.7))
    max_end = max(min_end, total_duration - min(0.6, total_duration * 0.08))
    active_end = min(max(offset, min_end), max_end)
    if active_end <= active_start:
        active_start = total_duration * 0.08
        active_end = total_duration * 0.92
    return total_duration, active_start, active_end


def _word_weights(words: list[str]) -> list[float]:
    return [max(1.0, len(w) * 0.35 + 0.65) for w in words]


def _format_karaoke_words(words: list[str], dur_sec: float) -> str:
    if not words:
        return ""
    weights = _word_weights(words)
    total_w = sum(weights)
    total_cs = max(len(words) * 8, round(dur_sec * 100))
    chunks: list[str] = []
    used_cs = 0
    for idx, (word, weight) in enumerate(zip(words, weights)):
        if idx == len(words) - 1:
            cs = max(8, total_cs - used_cs)
        else:
            cs = max(8, round(total_cs * (weight / total_w)))
            remaining_min = (len(words) - 1 - idx) * 8
            cs = min(cs, max(8, total_cs - used_cs - remaining_min))
        used_cs += cs
        chunks.append(f"{{\\kf{cs}}}{_ass_escape(word)}")
    return " ".join(chunks)


def _format_aligned_words(dialogue_start: float, words: list[dict[str, Any]]) -> str:
    """Format ASS \\k/\\kf tags on an integer centisecond grid so zero timing drift accumulates."""
    base_cs = round(float(dialogue_start) * 100)
    cur_cs = 0
    parts: list[str] = []
    for w in words:
        raw_s = float(w.get("start", dialogue_start))
        raw_e = float(w.get("end", raw_s + 0.12))
        w_start_cs = max(cur_cs, round(raw_s * 100) - base_cs)
        w_end_cs = max(w_start_cs + 6, round(raw_e * 100) - base_cs)
        gap_cs = w_start_cs - cur_cs
        dur_cs = w_end_cs - w_start_cs
        prefix = f"{{\\k{gap_cs}}}" if gap_cs > 0 else ""
        parts.append(f"{prefix}{{\\kf{dur_cs}}}{_ass_escape(str(w.get('text', '')))}")
        cur_cs = w_end_cs
    return " ".join(parts)


def apply_sync_offset(
    aligned_lines: list[dict[str, Any]],
    offset_ms: int,
    total_duration: float,
) -> list[dict[str, Any]]:
    shift = float(offset_ms) / 1000.0
    if abs(shift) < 1e-4 or not aligned_lines:
        return aligned_lines

    shifted: list[dict[str, Any]] = []
    max_t = max(0.2, float(total_duration))
    for item in aligned_lines:
        words_out: list[dict[str, Any]] = []
        for w in item.get("words") or []:
            ws = max(0.0, min(max_t - 0.06, float(w["start"]) + shift))
            we = max(ws + 0.06, min(max_t, float(w["end"]) + shift))
            words_out.append({"text": w["text"], "start": round(ws, 3), "end": round(we, 3)})

        if words_out:
            ls = words_out[0]["start"]
            le = max(ls + 0.08, min(max_t, float(item["end"]) + shift), words_out[-1]["end"])
        else:
            ls = max(0.0, min(max_t - 0.08, float(item["start"]) + shift))
            le = max(ls + 0.08, min(max_t, float(item["end"]) + shift))

        shifted.append({
            **item,
            "start": round(ls, 3),
            "end": round(le, 3),
            "words": words_out,
        })
    return shifted


def build_lrc_text(
    aligned_lines: list[dict[str, Any]],
    title: str = "",
    artist: str = "VDT Music Producer",
) -> str:
    rows: list[str] = []
    if title.strip():
        rows.append(f"[ti:{title.strip()}]")
    if artist.strip():
        rows.append(f"[ar:{artist.strip()}]")
    rows.append("[re:VDT Music Producer]")
    for item in aligned_lines:
        ts = _fmt_lrc_time(float(item["start"]))
        rows.append(f"[{ts}] {str(item.get('text') or '').strip()}")
    return "\n".join(rows) + "\n"


def build_karaoke_ass(
    lyrics: str,
    total_duration: float,
    active_start: float,
    active_end: float,
    title: str = "",
    subtitle: str = "",
    aligned_lines: list[dict[str, Any]] | None = None,
) -> str:
    header = "\n".join([
        "[Script Info]",
        "ScriptType: v4.00+",
        "PlayResX: 1280",
        "PlayResY: 720",
        "WrapStyle: 2",
        "ScaledBorderAndShadow: yes",
        "",
        "[V4+ Styles]",
        "Format: Name, Fontname, Fontsize, PrimaryColour, SecondaryColour, OutlineColour, BackColour, Bold, Italic, Underline, StrikeOut, ScaleX, ScaleY, Spacing, Angle, BorderStyle, Outline, Shadow, Alignment, MarginL, MarginR, MarginV, Encoding",
        f"Style: Header,{_DEFAULT_FONT},32,&H0024BFFB,&H00FFFFFF,&H000A0F1D,&H80000000,-1,0,0,0,100,100,0,0,1,2,1,8,40,40,32,1",
        f"Style: SubHeader,{_DEFAULT_FONT},20,&H00B8A394,&H00FFFFFF,&H000A0F1D,&H80000000,0,0,0,0,100,100,0,0,1,1,0,8,40,40,72,1",
        f"Style: Section,{_DEFAULT_FONT},22,&H00F8BD38,&H00FFFFFF,&H000A0F1D,&H80000000,-1,0,0,0,100,100,1,0,1,2,0,5,40,40,0,1",
        f"Style: Countdown,{_DEFAULT_FONT},26,&H0038BDF8,&H00FFFFFF,&H000A0F1D,&H80000000,-1,0,0,0,100,100,4,0,1,2,0,5,40,40,0,1",
        f"Style: KaraokeTop,{_DEFAULT_FONT},44,&H0024BFFB,&H00FFFFFF,&H00120B08,&H80000000,-1,0,0,0,100,100,0,0,1,3,2,5,60,60,0,1",
        f"Style: KaraokeBot,{_DEFAULT_FONT},44,&H0024BFFB,&H00FFFFFF,&H00120B08,&H80000000,-1,0,0,0,100,100,0,0,1,3,2,5,60,60,0,1",
        f"Style: KaraokeActive,{_DEFAULT_FONT},48,&H0024BFFB,&H00FFFFFF,&H00120B08,&H80000000,-1,0,0,0,100,100,0,0,1,3,2,5,60,60,0,1",
        f"Style: KaraokeNext,{_DEFAULT_FONT},30,&H66CBD5E1,&H66CBD5E1,&H80080D1A,&H00000000,-1,0,0,0,100,100,0,0,1,2,1,2,80,80,195,1",
        "",
        "[Events]",
        "Format: Layer, Start, End, Style, Name, MarginL, MarginR, MarginV, Effect, Text",
    ])

    events: list[str] = []
    full_end = _fmt_ass_time(total_duration)
    if title.strip():
        events.append(f"Dialogue: 2,0:00:00.00,{full_end},Header,,0,0,0,,{_ass_escape(title.strip())}")
    if subtitle.strip():
        events.append(f"Dialogue: 2,0:00:00.00,{full_end},SubHeader,,0,0,0,,{_ass_escape(subtitle.strip())}")

    if aligned_lines:
        prev_slot_dlg_end = [-1.0, -1.0]
        for idx, item in enumerate(aligned_lines):
            start_i = max(0.0, float(item["start"]))
            end_i = min(total_duration, max(start_i + 0.08, float(item["end"])))
            prev_end = float(aligned_lines[idx - 1]["end"]) if idx > 0 else 0.0
            gap_before = start_i - prev_end

            # Countdown dots (● ● ● -> ● ● -> ●) 1.5s before entry after intro or >= 2.8s instrumental break
            if (idx == 0 and start_i >= 2.0) or (idx > 0 and gap_before >= 2.8):
                for step_i, dots in enumerate(("● ● ●", "● ●", "●")):
                    d_s = max(0.05 if idx == 0 else prev_end + 0.1, start_i - 1.5 + step_i * 0.5)
                    d_e = max(d_s + 0.1, start_i - 1.5 + (step_i + 1) * 0.5)
                    if d_e > d_s and d_s < start_i:
                        events.append(
                            f"Dialogue: 1,{_fmt_ass_time(d_s)},{_fmt_ass_time(min(start_i, d_e))},Countdown,,0,0,0,,{{\\pos(640,250)}}{dots}"
                        )

            slot = idx % 2
            style_name = "KaraokeTop" if slot == 0 else "KaraokeBot"
            y_pos = 305 if slot == 0 else 390

            target_lead = 2.0 if (idx == 0 or gap_before >= 2.8) else 1.4
            dlg_start = max(0.0, start_i - target_lead)
            if prev_slot_dlg_end[slot] >= 0.0:
                dlg_start = max(dlg_start, prev_slot_dlg_end[slot] + 0.08)
            dlg_start = min(start_i, dlg_start)

            dlg_end = min(total_duration, end_i + 0.30)
            if idx + 2 < len(aligned_lines):
                next_same_start = float(aligned_lines[idx + 2]["start"])
                dlg_end = min(dlg_end, max(end_i, next_same_start - 0.15))
            dlg_end = max(dlg_start + 0.1, dlg_end)
            prev_slot_dlg_end[slot] = dlg_end

            section = str(item.get("section") or "")
            if section:
                events.append(
                    f"Dialogue: 1,{_fmt_ass_time(start_i)},{_fmt_ass_time(end_i)},Section,,0,0,0,,{{\\pos(640,205)}}[{_ass_escape(section)}]"
                )

            words = item.get("words") or []
            if words:
                k_text = _format_aligned_words(dlg_start, words)
            else:
                lead_cs = max(0, round((start_i - dlg_start) * 100))
                lead_tag = f"{{\\k{lead_cs}}}" if lead_cs > 0 else ""
                k_text = lead_tag + _format_karaoke_words(str(item["text"]).split(), end_i - start_i)

            events.append(
                f"Dialogue: 2,{_fmt_ass_time(dlg_start)},{_fmt_ass_time(dlg_end)},{style_name},,0,0,0,,{{\\pos(640,{y_pos})}}{k_text}"
            )

        return header + "\n" + "\n".join(events) + "\n"

    lines, has_empty_intro = parse_lyric_lines(lyrics)
    if not lines:
        events.append(f"Dialogue: 1,0:00:00.00,{full_end},KaraokeActive,,0,0,0,,{{\\pos(640,340)}}♪ INSTRUMENTAL ♪")
        return header + "\n" + "\n".join(events) + "\n"

    if has_empty_intro and active_start < 2.5 and total_duration > 15.0:
        active_start = min(3.5, total_duration * 0.08)
    if active_end <= active_start + 0.3:
        active_start = max(0.1, total_duration * 0.05)
        active_end = max(active_start + 0.5, total_duration - 0.1)

    line_weights: list[float] = []
    pause_flags: list[bool] = []
    for idx, item in enumerate(lines):
        words = item["text"].split()
        w = max(2.0, sum(_word_weights(words)))
        p = bool(item["pause_before"] and idx > 0)
        line_weights.append(w)
        pause_flags.append(p)

    pause_weight = 1.1
    total_units = sum(line_weights) + sum(pause_weight for p in pause_flags if p)
    span = max(0.5, active_end - active_start)
    unit_sec = span / total_units

    cursor = active_start
    timings: list[tuple[float, float]] = []
    for idx, (w, p) in enumerate(zip(line_weights, pause_flags)):
        if p:
            cursor += pause_weight * unit_sec
        line_dur = w * unit_sec
        start_i = cursor
        raw_end = cursor + line_dur
        gap = 0.08 if line_dur > 0.35 and idx < len(lines) - 1 else 0.0
        end_i = max(start_i + 0.12, raw_end - gap)
        timings.append((start_i, min(total_duration, end_i)))
        cursor = raw_end

    for idx, (item, (start_i, end_i)) in enumerate(zip(lines, timings)):
        t_start = _fmt_ass_time(start_i)
        t_end = _fmt_ass_time(end_i)
        if item["section"]:
            events.append(
                f"Dialogue: 1,{t_start},{t_end},Section,,0,0,0,,{{\\pos(640,205)}}[{_ass_escape(item['section'])}]"
            )
        words = item["text"].split()
        k_text = _format_karaoke_words(words, end_i - start_i)
        events.append(
            f"Dialogue: 2,{t_start},{t_end},KaraokeActive,,0,0,0,,{{\\pos(640,340)}}{k_text}"
        )
        if idx + 1 < len(lines):
            next_text = _ass_escape(lines[idx + 1]["text"])
            events.append(f"Dialogue: 1,{t_start},{t_end},KaraokeNext,,0,0,0,,Tiếp theo: {next_text}")

    return header + "\n" + "\n".join(events) + "\n"


def align_lyrics_with_whisper(
    ffmpeg: str,
    audio_path: Path,
    lyrics: str,
    vocal_language: str = "vi",
    acestep_dir: Path | None = None,
    model_name: str = "auto",
    device: str = "auto",
    lyrics_mode: str = "matched",
    separate_vocals: bool = True,
    debug_out: dict[str, Any] | None = None,
) -> tuple[list[dict[str, Any]] | None, str]:
    mode = "transcribed" if str(lyrics_mode or "").lower() == "transcribed" else "matched"
    parsed_lines, _ = parse_lyric_lines(lyrics)
    if mode != "transcribed" and not parsed_lines:
        return None, "instrumental"

    if debug_out is not None:
        debug_out.setdefault("total_lines", len(parsed_lines))
        debug_out.setdefault("skipped_lines", 0)

    if importlib.util.find_spec("stable_whisper") is not None:
        try:
            from . import align_worker

            out = align_worker.align_lyrics(
                audio_path=audio_path,
                lyrics=lyrics,
                ffmpeg=ffmpeg,
                vocal_language=vocal_language,
                model_name=model_name,
                device=device,
                lyrics_mode=mode,
                separate_vocals=separate_vocals,
            )
            aligned = out.get("lines") or []
            if debug_out is not None:
                debug_out["total_lines"] = int(out.get("total_lines", len(aligned)))
                debug_out["skipped_lines"] = int(out.get("skipped_lines", 0))
            if aligned:
                return aligned, str(out.get("engine") or f"whisper-{model_name}")
        except Exception as exc:
            if debug_out is not None:
                debug_out["error"] = str(exc)[-600:]
        return None, "heuristic"

    if acestep_dir is not None and ALIGN_WORKER_PATH.is_file():
        py = find_acestep_python(Path(acestep_dir))
        if py is not None:
            handle = tempfile.NamedTemporaryFile(mode="w", suffix=".json", encoding="utf-8", delete=False)
            spec_path = Path(handle.name)
            try:
                handle.write(json.dumps({
                    "audio_path": str(Path(audio_path).resolve()),
                    "lyrics": lyrics,
                    "ffmpeg": ffmpeg,
                    "vocal_language": vocal_language,
                    "model_name": model_name,
                    "device": device,
                    "lyrics_mode": mode,
                    "separate_vocals": separate_vocals,
                }, ensure_ascii=False))
                handle.close()
                res = subprocess.run(
                    [str(py), str(ALIGN_WORKER_PATH), str(spec_path)],
                    capture_output=True,
                    text=True,
                    encoding="utf-8",
                    errors="replace",
                    timeout=240,
                )
                if res.returncode == 0:
                    for line in res.stdout.splitlines():
                        if line.startswith("ALIGN_JSON:"):
                            out = json.loads(line[len("ALIGN_JSON:"):])
                            aligned = out.get("lines") or []
                            if debug_out is not None:
                                debug_out["total_lines"] = int(out.get("total_lines", len(aligned)))
                                debug_out["skipped_lines"] = int(out.get("skipped_lines", 0))
                            if aligned:
                                return aligned, str(out.get("engine") or f"whisper-{model_name}")
                elif debug_out is not None:
                    debug_out["error"] = (res.stderr or res.stdout or f"rc={res.returncode}")[-600:]
            except Exception as exc:
                if debug_out is not None:
                    debug_out["error"] = str(exc)[-600:]
            finally:
                spec_path.unlink(missing_ok=True)

    return None, "heuristic"


def render_karaoke_mp4(
    ffmpeg: str,
    audio_path: Path,
    mp4_out: Path,
    lyrics: str,
    title: str = "",
    subtitle: str = "",
    vocal_language: str = "vi",
    acestep_dir: Path | None = None,
    use_whisper_align: bool = True,
    align_info: dict[str, Any] | None = None,
    device: str = "auto",
    model_name: str = "auto",
    metadata: dict[str, str] | None = None,
    sync_offset_ms: int = 0,
    lyrics_mode: str = "matched",
    separate_vocals: bool = True,
) -> Path:
    audio_path = Path(audio_path).resolve()
    mp4_out = Path(mp4_out).resolve()
    mp4_out.parent.mkdir(parents=True, exist_ok=True)

    total_duration, active_start, active_end = detect_audio_window(ffmpeg, audio_path)
    aligned: list[dict[str, Any]] | None = None
    align_engine = "heuristic"
    dbg: dict[str, Any] = {}
    if use_whisper_align and (lyrics.strip() or str(lyrics_mode).lower() == "transcribed"):
        aligned, align_engine = align_lyrics_with_whisper(
            ffmpeg=ffmpeg,
            audio_path=audio_path,
            lyrics=lyrics,
            vocal_language=vocal_language,
            acestep_dir=acestep_dir,
            model_name=model_name,
            device=device,
            lyrics_mode=lyrics_mode,
            separate_vocals=separate_vocals,
            debug_out=dbg,
        )
    if aligned and sync_offset_ms:
        aligned = apply_sync_offset(aligned, sync_offset_ms, total_duration)

    lrc_name: str | None = None
    if aligned:
        lrc_path = mp4_out.parent / f"{mp4_out.stem}.lrc"
        artist_tag = str((metadata or {}).get("artist") or "VDT Music Producer")
        lrc_path.write_text(build_lrc_text(aligned, title=title or mp4_out.stem, artist=artist_tag), encoding="utf-8")
        lrc_name = lrc_path.name

    if align_info is not None:
        align_info["engine"] = align_engine
        align_info["aligned_lines"] = len(aligned or [])
        align_info["total_lines"] = int(dbg.get("total_lines", len(aligned or []) or len(parse_lyric_lines(lyrics)[0])))
        align_info["skipped_lines"] = int(dbg.get("skipped_lines", 0))
        align_info["sync_offset_ms"] = int(sync_offset_ms)
        align_info["lrc"] = lrc_name
        if dbg.get("error"):
            align_info["error"] = dbg["error"]

    ass_text = build_karaoke_ass(
        lyrics=lyrics,
        total_duration=total_duration,
        active_start=active_start,
        active_end=active_end,
        title=title or mp4_out.stem,
        subtitle=subtitle,
        aligned_lines=aligned,
    )

    mp4_meta = metadata or build_media_metadata(
        title=title or mp4_out.stem,
        vocal_language=vocal_language,
        lyrics=lyrics,
        comment=subtitle or "VDT Music Producer Karaoke",
    )
    ass_path = mp4_out.parent / f".{mp4_out.stem}.karaoke.ass"
    ass_path.write_text(ass_text, encoding="utf-8-sig")
    try:
        fc = (
            f"color=c=#0b1020:s=1280x720:r=30:d={total_duration:.3f}[bg];"
            f"[0:a]showwaves=s=1280x140:mode=cline:rate=30:colors=0x38bdf8|0xf59e0b[wave];"
            f"[bg][wave]overlay=0:565:shortest=1,ass={ass_path.name}[v]"
        )
        res = subprocess.run(
            [
                ffmpeg, "-y", "-v", "error",
                "-i", str(audio_path),
                "-filter_complex", fc,
                "-map", "[v]", "-map", "0:a",
                "-c:v", "libx264", "-preset", "fast", "-crf", "22", "-pix_fmt", "yuv420p",
                "-c:a", "aac", "-b:a", "192k", "-ar", "48000",
                "-shortest", "-movflags", "+faststart",
                *metadata_ffmpeg_args(mp4_meta, include_tbpm=False),
                str(mp4_out),
            ],
            cwd=str(mp4_out.parent),
            capture_output=True,
            text=True,
        )
        if res.returncode != 0:
            raise RuntimeError(res.stderr.strip() or f"FFmpeg exited with code {res.returncode}")
    finally:
        ass_path.unlink(missing_ok=True)

    return mp4_out
