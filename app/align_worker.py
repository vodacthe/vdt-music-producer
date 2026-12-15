"""Whisper cross-attention DTW forced alignment worker (via stable-ts)."""
from __future__ import annotations

import json
import os
from pathlib import Path
import re
import subprocess
import sys
from typing import Any

import numpy as np

for _proxy in ("http_proxy", "https_proxy", "HTTP_PROXY", "HTTPS_PROXY", "ALL_PROXY"):
    os.environ.pop(_proxy, None)

_APP_ROOT = str(Path(__file__).resolve().parent.parent)
if _APP_ROOT not in sys.path:
    sys.path.insert(0, _APP_ROOT)

_PARENS_RE = re.compile(r"[()\"“”']")


def _extract_vocal_pcm(ffmpeg: str, audio_path: Path) -> tuple[np.ndarray, float]:
    res = subprocess.run(
        [
            ffmpeg, "-y", "-v", "error", "-i", str(audio_path),
            "-af", "highpass=f=120,lowpass=f=6000",
            "-ac", "1", "-ar", "16000", "-f", "s16le", "-",
        ],
        check=True,
        capture_output=True,
    )
    samples = np.frombuffer(res.stdout, dtype=np.int16).astype(np.float32) / 32768.0
    total_duration = max(1.0, len(samples) / 16000.0)
    return samples, total_duration


def _clean_for_align(line_text: str) -> str:
    cleaned = _PARENS_RE.sub(" ", line_text)
    cleaned = re.sub(r"\.\.\.+", " ", cleaned)
    cleaned = re.sub(r"\s+", " ", cleaned).strip()
    return cleaned or line_text.strip()


def _raw_words(result: Any) -> list[tuple[float, float]]:
    out: list[tuple[float, float]] = []
    if hasattr(result, "all_words"):
        for w in result.all_words():
            s = float(getattr(w, "start", 0.0) or 0.0)
            e = float(getattr(w, "end", s) or s)
            out.append((s, max(s, e)))
        return out
    for seg in getattr(result, "segments", []) or []:
        for w in getattr(seg, "words", []) or []:
            s = float(getattr(w, "start", 0.0) or 0.0)
            e = float(getattr(w, "end", s) or s)
            out.append((s, max(s, e)))
    return out


def _map_segments_to_lines(lines: list[dict[str, Any]], result: Any) -> list[list[tuple[float, float]]]:
    segments = list(getattr(result, "segments", []) or [])
    if len(segments) == len(lines):
        per_line: list[list[tuple[float, float]]] = []
        matched = True
        for item, seg in zip(lines, segments):
            orig_words = item["text"].split()
            seg_words = list(getattr(seg, "words", []) or [])
            if len(seg_words) >= max(1, len(orig_words) // 2) and seg_words:
                mapped: list[tuple[float, float]] = []
                if len(seg_words) == len(orig_words):
                    mapped = [(float(w.start), max(float(w.start), float(w.end))) for w in seg_words]
                else:
                    s0 = float(seg_words[0].start)
                    e0 = max(s0, float(seg_words[-1].end))
                    step = (e0 - s0) / max(1, len(orig_words))
                    mapped = [(s0 + i * step, s0 + (i + 1) * step) for i in range(len(orig_words))]
                per_line.append(mapped)
            else:
                matched = False
                break
        if matched:
            return per_line

    flat = _raw_words(result)
    per_line = []
    idx = 0
    for item in lines:
        n = max(1, len(item["text"].split()))
        chunk = flat[idx: idx + n]
        idx += n
        if not chunk and flat:
            last_t = flat[-1][1]
            chunk = [(last_t, last_t)] * n
        elif len(chunk) < n and chunk:
            last_t = chunk[-1][1]
            chunk.extend([(last_t, last_t)] * (n - len(chunk)))
        per_line.append(chunk)
    return per_line


def _sanitize_alignment(
    lines: list[dict[str, Any]],
    per_line_words: list[list[tuple[float, float]]],
    total_duration: float,
) -> list[dict[str, Any]]:
    # Detect degenerate no-speech alignment (>60% zero-width or identical timestamps)
    all_pairs = [p for row in per_line_words for p in row]
    if not all_pairs:
        return []
    zero_width = sum(1 for s, e in all_pairs if (e - s) < 0.015)
    distinct_starts = len({round(s, 2) for s, _ in all_pairs})
    if zero_width > 0.6 * len(all_pairs) or distinct_starts < max(2, len(lines) // 3):
        return []

    aligned: list[dict[str, Any]] = []
    cursor = 0.0
    total_lines = len(lines)

    for li, (item, raw_spans) in enumerate(zip(lines, per_line_words)):
        orig_words = item["text"].split()
        words_out: list[dict[str, Any]] = []
        for wi, w_txt in enumerate(orig_words):
            s_raw, e_raw = raw_spans[wi] if wi < len(raw_spans) else (cursor, cursor + 0.18)
            s = max(cursor, min(total_duration, float(s_raw)))
            e = max(s, min(total_duration, float(e_raw)))

            dur = e - s
            if dur > 1.8:
                cap = min(1.2, 0.35 + 0.08 * len(w_txt))
                if wi == 0:
                    s = max(cursor, e - cap)
                else:
                    e = min(total_duration, s + cap)
            if e - s < 0.06:
                e = min(total_duration, s + 0.06)
            cursor = e
            words_out.append({"text": w_txt, "start": round(s, 3), "end": round(e, 3)})

        if not words_out:
            continue
        line_start = words_out[0]["start"]
        line_end = words_out[-1]["end"]
        aligned.append({
            "text": item["text"],
            "section": item.get("section", ""),
            "pause_before": bool(item.get("pause_before", False)),
            "start": line_start,
            "end": line_end,
            "words": words_out,
        })

    for i in range(len(aligned)):
        desired_end = min(total_duration, aligned[i]["end"] + 0.25)
        if i + 1 < len(aligned):
            next_start = aligned[i + 1]["start"]
            desired_end = min(desired_end, max(aligned[i]["words"][-1]["end"], next_start - 0.04))
        aligned[i]["end"] = round(max(aligned[i]["start"] + 0.08, desired_end), 3)

    return aligned if len(aligned) == total_lines else []


def align_lyrics(
    audio_path: str | Path,
    lyrics: str,
    ffmpeg: str,
    vocal_language: str = "vi",
    model_name: str = "auto",
    device: str = "auto",
) -> dict[str, Any]:
    from app.karaoke import parse_lyric_lines
    import stable_whisper
    import torch

    lines, _ = parse_lyric_lines(lyrics)
    if not lines:
        return {"engine": "none", "total_duration": 0.0, "lines": []}

    joined_text = "\n".join(_clean_for_align(item["text"]) for item in lines)
    lang = None if vocal_language in ("", "auto", "unknown") else vocal_language

    samples, total_duration = _extract_vocal_pcm(ffmpeg, Path(audio_path))
    if len(samples) < 1600:
        return {"engine": "fallback_no_speech", "total_duration": total_duration, "lines": []}

    req_dev = str(device or "auto").lower()
    effective_dev = "cpu" if (req_dev == "cpu" or not torch.cuda.is_available()) else "cuda"
    chosen = ("turbo" if effective_dev != "cpu" else "small") if (not model_name or model_name == "auto") else model_name

    attempts: list[tuple[str, str]] = [(chosen, effective_dev)]
    if effective_dev != "cpu":
        attempts.append((chosen, "cpu"))
    if ("small", "cpu") not in attempts:
        attempts.append(("small", "cpu"))

    last_err: Exception | None = None
    for m_name, dev in attempts:
        model = None
        try:
            model = stable_whisper.load_model(m_name, device=dev)
            result = model.align(
                samples,
                joined_text,
                language=lang,
                original_split=True,
                vad=False,
                regroup=False,
                suppress_silence=True,
            )
            per_line = _map_segments_to_lines(lines, result)
            sanitized = _sanitize_alignment(lines, per_line, total_duration)
            if not sanitized:
                return {
                    "engine": "fallback_no_speech",
                    "total_duration": total_duration,
                    "lines": [],
                }
            return {
                "engine": f"whisper-{m_name}",
                "total_duration": total_duration,
                "lines": sanitized,
            }
        except Exception as exc:
            last_err = exc
        finally:
            if model is not None:
                del model
            if torch.cuda.is_available():
                torch.cuda.empty_cache()

    raise RuntimeError(f"Whisper alignment failed: {last_err}")


def main() -> None:
    if len(sys.argv) < 2:
        raise SystemExit("Usage: align_worker.py <spec.json>")
    spec = json.loads(Path(sys.argv[1]).read_text(encoding="utf-8"))
    import imageio_ffmpeg

    ffmpeg = spec.get("ffmpeg") or imageio_ffmpeg.get_ffmpeg_exe()
    out = align_lyrics(
        audio_path=spec["audio_path"],
        lyrics=spec["lyrics"],
        ffmpeg=ffmpeg,
        vocal_language=str(spec.get("vocal_language") or "vi"),
        model_name=str(spec.get("model_name") or "auto"),
        device=str(spec.get("device") or "auto"),
    )
    print("ALIGN_JSON:" + json.dumps(out, ensure_ascii=False), flush=True)


if __name__ == "__main__":
    main()
