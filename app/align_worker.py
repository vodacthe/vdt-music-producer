"""Vocal separation (HDEMUCS) + Whisper transcribe-anchored karaoke alignment worker."""
from __future__ import annotations

from difflib import SequenceMatcher
import json
import os
from pathlib import Path
import re
import subprocess
import sys
from typing import Any
import unicodedata

import numpy as np

for _proxy in ("http_proxy", "https_proxy", "HTTP_PROXY", "HTTPS_PROXY", "ALL_PROXY"):
    os.environ.pop(_proxy, None)

_APP_ROOT = str(Path(__file__).resolve().parent.parent)
if _APP_ROOT not in sys.path:
    sys.path.insert(0, _APP_ROOT)

_PARENS_RE = re.compile(r"[()\"“”']")
_EDGE_PUNCT_RE = re.compile(r"^[^\w]+|[^\w]+$", re.UNICODE)
_STOPWORDS_NO_SPLIT = {"khong", "la", "mot", "hai", "ba", "cho", "cua"}
_HALLUCINATION_PHRASES = (
    "subscribe",
    "la la school",
    "lalaschool",
    "dang ky kenh",
    "video hap dan",
    "cam on cac ban da xem",
    "thanks for watching",
    "amara.org",
)
_NUMBER_VARIANTS: dict[str, list[str]] = {
    "0": ["khong"],
    "1": ["mot"],
    "2": ["hai"],
    "3": ["ba"],
    "4": ["bon", "tu"],
    "5": ["nam", "lam"],
    "6": ["sau"],
    "7": ["bay"],
    "8": ["tam"],
    "9": ["chin"],
    "10": ["muoi"],
    "30": ["ba muoi", "ba"],
    "60": ["sau muoi", "sau"],
    "2026": ["hai khong hai sau", "hai nghin khong tram hai sau"],
    "f1": ["f1", "emphan"],
    "drs": ["drs"],
    "fps": ["fps", "f", "phep"],
}


def _extract_vocal_pcm(ffmpeg: str, audio_path: Path) -> tuple[np.ndarray, float]:
    res = subprocess.run(
        [
            ffmpeg, "-y", "-v", "error", "-i", str(audio_path),
            "-af", "highpass=f=140,lowpass=f=5000",
            "-ac", "1", "-ar", "16000", "-f", "s16le", "-",
        ],
        check=True,
        capture_output=True,
    )
    samples = np.frombuffer(res.stdout, dtype=np.int16).astype(np.float32) / 32768.0
    total_duration = max(1.0, len(samples) / 16000.0)
    return samples, total_duration


def separate_vocals_hdemucs(
    ffmpeg: str,
    audio_path: Path,
    device: str = "auto",
) -> tuple[np.ndarray, float, bool]:
    """Isolate lead vocals via torchaudio HDEMUCS, falling back to bandpass PCM on error."""
    try:
        import torch
        import torchaudio

        bundle = torchaudio.pipelines.HDEMUCS_HIGH_MUSDB_PLUS
        target_sr = int(getattr(bundle, "sample_rate", 44100))
        res = subprocess.run(
            [
                ffmpeg, "-y", "-v", "error", "-i", str(audio_path),
                "-ac", "2", "-ar", str(target_sr), "-f", "f32le", "-",
            ],
            check=True,
            capture_output=True,
        )
        raw = np.frombuffer(res.stdout, dtype=np.float32)
        if len(raw) < target_sr * 2:
            s, d = _extract_vocal_pcm(ffmpeg, audio_path)
            return s, d, False

        stereo = torch.from_numpy(raw.reshape(-1, 2).T.copy())
        total_duration = max(1.0, stereo.shape[-1] / float(target_sr))

        # ROCm MIOpen Conv2d workspace solver hangs on HDEMUCS; keep ROCm/CPU on CPU, CUDA on GPU.
        req_dev = str(device or "auto").lower()
        is_rocm = bool(getattr(torch.version, "hip", None))
        use_cuda = (req_dev != "cpu") and torch.cuda.is_available() and not is_rocm
        sep_dev = "cuda" if use_cuda else "cpu"

        model = bundle.get_model().to(sep_dev).eval()
        try:
            ref = stereo.mean(0)
            mean = ref.mean()
            std = ref.std() + 1e-8
            mix = (stereo - mean) / std
            total_frames = mix.shape[-1]
            seg_len = int(15.0 * target_sr)
            hop = max(1, int(seg_len * 0.9))
            out = torch.zeros_like(mix)
            weight = torch.zeros(total_frames)
            win = torch.hann_window(seg_len)

            with torch.inference_mode():
                for start in range(0, total_frames, hop):
                    end = min(total_frames, start + seg_len)
                    chunk = mix[:, start:end]
                    pad = seg_len - chunk.shape[-1]
                    if pad > 0:
                        chunk = torch.nn.functional.pad(chunk, (0, pad))
                    est = model(chunk.unsqueeze(0).to(sep_dev))[0, 3].cpu()[:, : end - start]
                    w = win[: end - start] if (start > 0 and end < total_frames) else torch.ones(end - start)
                    out[:, start:end] += est * w
                    weight[start:end] += w

            vocals = (out / weight.clamp(min=1e-6)) * std + mean
            mono_16k = torchaudio.functional.resample(vocals.mean(0), target_sr, 16000)
            samples_16k = mono_16k.numpy().astype(np.float32)
            return samples_16k, total_duration, True
        finally:
            del model
            if torch.cuda.is_available():
                torch.cuda.empty_cache()
    except Exception:
        s, d = _extract_vocal_pcm(ffmpeg, audio_path)
        return s, d, False


def compute_vocal_rms(samples_16k: np.ndarray, frame_ms: int = 20) -> np.ndarray:
    frame_len = max(160, int(16000 * frame_ms / 1000))
    usable = (len(samples_16k) // frame_len) * frame_len
    if usable <= 0:
        return np.zeros(0, dtype=np.float32)
    frames = samples_16k[:usable].reshape(-1, frame_len)
    return np.sqrt(np.mean(frames * frames, axis=1)).astype(np.float32)


def _vocal_threshold(vocal_rms: np.ndarray) -> float:
    if len(vocal_rms) == 0:
        return 0.0
    peak = float(np.percentile(vocal_rms, 98))
    return max(0.008, 0.11 * peak)


def find_vocal_bounds(
    vocal_rms: np.ndarray | None,
    start_sec: float,
    end_sec: float,
    frame_sec: float = 0.02,
    pad_sec: float = 0.25,
) -> tuple[float, float]:
    if vocal_rms is None or len(vocal_rms) == 0 or end_sec <= start_sec:
        return start_sec, end_sec
    thresh = _vocal_threshold(vocal_rms)
    i0 = max(0, int((start_sec - pad_sec) / frame_sec))
    i1 = min(len(vocal_rms) - 1, int((end_sec + pad_sec) / frame_sec))
    if i1 < i0:
        return start_sec, end_sec
    active = [idx for idx in range(i0, i1 + 1) if float(vocal_rms[idx]) >= thresh]
    if not active:
        return start_sec, end_sec
    v_start = max(0.0, active[0] * frame_sec - 0.04)
    v_end = min(len(vocal_rms) * frame_sec, (active[-1] + 1) * frame_sec + 0.06)
    return v_start, max(v_start + 0.08, v_end)


def find_active_vocal_burst(
    vocal_rms: np.ndarray | None,
    window_start: float,
    window_end: float,
    frame_sec: float = 0.02,
    min_dur: float = 0.45,
) -> tuple[float, float] | None:
    if vocal_rms is None or len(vocal_rms) == 0 or window_end - window_start < min_dur:
        return None
    thresh = _vocal_threshold(vocal_rms)
    i0 = max(0, int(window_start / frame_sec))
    i1 = min(len(vocal_rms) - 1, int(window_end / frame_sec))
    if i1 <= i0:
        return None

    best_span: tuple[int, int] | None = None
    cur_start: int | None = None
    gap_tol = 6  # allow brief 120ms consonant gaps inside a phrase
    silence_run = 0
    last_active = -1
    for idx in range(i0, i1 + 1):
        if float(vocal_rms[idx]) >= thresh:
            if cur_start is None:
                cur_start = idx
            last_active = idx
            silence_run = 0
        elif cur_start is not None:
            silence_run += 1
            if silence_run > gap_tol:
                if (last_active - cur_start + 1) * frame_sec >= min_dur:
                    if best_span is None or (last_active - cur_start) > (best_span[1] - best_span[0]):
                        best_span = (cur_start, last_active)
                cur_start = None
                silence_run = 0
    if cur_start is not None and last_active >= cur_start:
        if (last_active - cur_start + 1) * frame_sec >= min_dur:
            if best_span is None or (last_active - cur_start) > (best_span[1] - best_span[0]):
                best_span = (cur_start, last_active)
    if best_span is None:
        return None
    b_start = max(window_start, best_span[0] * frame_sec)
    b_end = min(window_end, (best_span[1] + 1) * frame_sec)
    if b_end - b_start < min_dur:
        return None
    return b_start, b_end


def normalize_token(token: str) -> str:
    cleaned = _EDGE_PUNCT_RE.sub("", (token or "").strip())
    cleaned = cleaned.replace("đ", "d").replace("Đ", "D")
    nfkd = unicodedata.normalize("NFKD", cleaned)
    ascii_only = "".join(ch for ch in nfkd if not unicodedata.combining(ch))
    return re.sub(r"[^a-z0-9]+", "", ascii_only.lower())


def expand_token_variants(norm_tok: str) -> list[str]:
    if not norm_tok:
        return []
    variants = [norm_tok]
    if norm_tok in _NUMBER_VARIANTS:
        for alt in _NUMBER_VARIANTS[norm_tok]:
            joined = re.sub(r"[^a-z0-9]+", "", alt.lower())
            if joined and joined not in variants:
                variants.append(joined)
            if norm_tok.isdigit():
                for sub in alt.lower().split():
                    if sub and sub not in _STOPWORDS_NO_SPLIT and sub not in variants:
                        variants.append(sub)
    return variants


def token_similarity(a: str, b: str) -> float:
    na = normalize_token(a)
    nb = normalize_token(b)
    if not na or not nb:
        return 0.0
    if na == nb:
        return 1.0
    va = expand_token_variants(na)
    vb = expand_token_variants(nb)
    best = 0.0
    for xa in va:
        for xb in vb:
            if xa == xb:
                return 0.96
            ratio = SequenceMatcher(None, xa, xb).ratio()
            # Mild onset bonus for short Vietnamese syllables with shared initial consonant
            if xa[0] == xb[0] and len(xa) >= 2 and len(xb) >= 2:
                ratio = min(1.0, ratio + 0.08)
            if ratio > best:
                best = ratio
    return best


def _word_weight(word_text: str) -> float:
    return max(1.0, len(word_text) * 0.35 + 0.65)


def _distribute_words(words: list[str], start_sec: float, end_sec: float) -> list[dict[str, Any]]:
    if not words:
        return []
    span = max(len(words) * 0.06, end_sec - start_sec)
    weights = [_word_weight(w) for w in words]
    total_w = max(1e-6, sum(weights))
    cursor = start_sec
    out: list[dict[str, Any]] = []
    for i, (w_txt, wt) in enumerate(zip(words, weights)):
        if i == len(words) - 1:
            w_end = max(cursor + 0.06, start_sec + span)
        else:
            w_end = max(cursor + 0.06, cursor + span * (wt / total_w))
        out.append({"text": w_txt, "start": round(cursor, 3), "end": round(w_end, 3)})
        cursor = w_end
    return out


def _cluster_line_matches(
    matches: list[tuple[int, int, float]],
    transcript_words: list[dict[str, Any]],
    gap_break_sec: float = 2.2,
) -> list[tuple[int, int, float]]:
    if len(matches) <= 1:
        return matches
    clusters: list[list[tuple[int, int, float]]] = [[matches[0]]]
    for item in matches[1:]:
        prev_ti = clusters[-1][-1][1]
        cur_ti = item[1]
        gap = float(transcript_words[cur_ti]["start"]) - float(transcript_words[prev_ti]["end"])
        if gap > gap_break_sec:
            clusters.append([item])
        else:
            clusters[-1].append(item)
    return max(clusters, key=lambda c: (sum(x[2] for x in c), len(c)))


def _transcript_words_from_result(result: Any) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    words: list[dict[str, Any]] = []
    segments_out: list[dict[str, Any]] = []
    for seg in getattr(result, "segments", []) or []:
        seg_words_raw = list(getattr(seg, "words", []) or [])
        seg_words: list[dict[str, Any]] = []
        for w in seg_words_raw:
            txt = str(getattr(w, "word", "") or "").strip()
            if not txt:
                continue
            s = float(getattr(w, "start", 0.0) or 0.0)
            e = max(s + 0.05, float(getattr(w, "end", s + 0.05) or (s + 0.05)))
            item = {
                "text": txt,
                "start": round(s, 3),
                "end": round(e, 3),
                "prob": float(getattr(w, "probability", 0.5) or 0.5),
            }
            words.append(item)
            seg_words.append(item)
        seg_text = str(getattr(seg, "text", "") or "").strip()
        if seg_words:
            segments_out.append({
                "text": seg_text or " ".join(w["text"] for w in seg_words),
                "start": seg_words[0]["start"],
                "end": seg_words[-1]["end"],
                "words": seg_words,
            })
        elif seg_text:
            s = float(getattr(seg, "start", 0.0) or 0.0)
            e = max(s + 0.1, float(getattr(seg, "end", s + 0.2) or (s + 0.2)))
            toks = seg_text.split()
            dist = _distribute_words(toks, s, e)
            words.extend({**d, "prob": 0.4} for d in dist)
            segments_out.append({"text": seg_text, "start": round(s, 3), "end": round(e, 3), "words": dist})
    return words, segments_out


def _ascii_lower(text: str) -> str:
    txt = (text or "").replace("đ", "d").replace("Đ", "D")
    nfkd = unicodedata.normalize("NFKD", txt)
    ascii_only = "".join(ch for ch in nfkd if not unicodedata.combining(ch))
    return re.sub(r"\s+", " ", ascii_only).strip().lower()


def _filter_hallucinated_segments(
    segments: list[dict[str, Any]],
    vocal_rms: np.ndarray | None = None,
    frame_sec: float = 0.02,
) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    """Drop Whisper silence/outro hallucinations and return (filtered_words, filtered_segments)."""
    kept_segs: list[dict[str, Any]] = []
    kept_words: list[dict[str, Any]] = []
    ref_p95 = max(1e-4, float(np.percentile(vocal_rms, 95))) if (vocal_rms is not None and len(vocal_rms) > 0) else 1.0

    for seg in segments:
        norm_text = _ascii_lower(str(seg.get("text") or ""))
        if any(phrase in norm_text for phrase in _HALLUCINATION_PHRASES):
            continue
        if vocal_rms is not None and len(vocal_rms) > 0:
            s_i = max(0, min(len(vocal_rms) - 1, int(float(seg.get("start", 0.0)) / frame_sec)))
            e_i = max(s_i + 1, min(len(vocal_rms), int(float(seg.get("end", 0.0)) / frame_sec) + 1))
            if float(np.max(vocal_rms[s_i:e_i])) / ref_p95 < 0.08:
                continue
        kept_segs.append(seg)
        kept_words.extend(seg.get("words") or [])
    return kept_words, kept_segs


def align_lines_to_transcript(
    lines: list[dict[str, Any]],
    transcript_words: list[dict[str, Any]],
    vocal_rms: np.ndarray | None,
    total_duration: float,
    frame_sec: float = 0.02,
) -> tuple[list[dict[str, Any]], int]:
    """Align script lines monotonically against Whisper transcript word anchors."""
    if not lines:
        return [], 0

    flat_script: list[tuple[int, int, str, str]] = []
    line_word_lists: list[list[str]] = []
    for li, item in enumerate(lines):
        orig_words = str(item.get("text") or "").split()
        line_word_lists.append(orig_words)
        for wi, raw_w in enumerate(orig_words):
            flat_script.append((li, wi, raw_w, normalize_token(raw_w)))

    n = len(flat_script)
    m = len(transcript_words)
    if n == 0 or m == 0:
        return [], len(lines)

    # Monotonic semi-global DP: align every script word index i in [0..n] to transcript word j in [0..m]
    skip_script = -0.14
    skip_trans = -0.06
    dp = np.zeros((n + 1, m + 1), dtype=np.float32)
    bt = np.zeros((n + 1, m + 1), dtype=np.int8)  # 1=diag(match), 2=up(skip script), 3=left(skip trans)
    for i in range(1, n + 1):
        dp[i, 0] = dp[i - 1, 0] + skip_script
        bt[i, 0] = 2
    for j in range(1, m + 1):
        dp[0, j] = dp[0, j - 1] + skip_trans
        bt[0, j] = 3

    tw_texts = [str(tw.get("text") or "") for tw in transcript_words]
    tw_norms = [normalize_token(t) for t in tw_texts]
    has_rms = vocal_rms is not None and len(vocal_rms) > 0
    if has_rms:
        assert vocal_rms is not None
        ref_p95 = max(1e-4, float(np.percentile(vocal_rms, 95)))
        tw_energy: list[float] = []
        for tw in transcript_words:
            i0 = max(0, min(len(vocal_rms) - 1, int(float(tw["start"]) / frame_sec)))
            i1 = max(i0 + 1, min(len(vocal_rms), int(float(tw["end"]) / frame_sec) + 1))
            tw_energy.append(min(1.0, max(0.0, float(np.max(vocal_rms[i0:i1])) / ref_p95)))
    else:
        tw_energy = [1.0] * m
    tw_prob = [min(1.0, max(0.0, float(tw.get("prob", 0.5) or 0.5))) for tw in transcript_words]

    for i in range(1, n + 1):
        sw_raw = flat_script[i - 1][2]
        sw_norm = flat_script[i - 1][3]
        for j in range(1, m + 1):
            sim = token_similarity(sw_raw, tw_texts[j - 1])
            bonus = 0.25 if (sw_norm and sw_norm == tw_norms[j - 1]) else 0.0
            quality_bonus = 0.08 * (tw_energy[j - 1] - 0.5) + 0.04 * (tw_prob[j - 1] - 0.5) - 1e-4 * (j - 1)
            match_val = dp[i - 1, j - 1] + (sim - 0.38) + bonus + quality_bonus
            up_val = dp[i - 1, j] + skip_script
            left_val = dp[i, j - 1] + skip_trans
            if match_val >= up_val and match_val >= left_val and sim >= 0.38:
                dp[i, j] = match_val
                bt[i, j] = 1
            elif up_val >= left_val:
                dp[i, j] = up_val
                bt[i, j] = 2
            else:
                dp[i, j] = left_val
                bt[i, j] = 3

    best_j = int(np.argmax(dp[n]))
    pairs_per_line: list[list[tuple[int, int, float]]] = [[] for _ in lines]
    consumed_trans: set[int] = set()
    i, j = n, best_j
    while i > 0 and j > 0:
        move = int(bt[i, j])
        if move == 1:
            li, wi, sw_raw, _ = flat_script[i - 1]
            sim = token_similarity(sw_raw, tw_texts[j - 1])
            pairs_per_line[li].append((wi, j - 1, sim))
            i -= 1
            j -= 1
        elif move == 2:
            i -= 1
        else:
            j -= 1

    # Select cohesive temporal cluster per line & verify line match confidence
    matched_clusters: dict[int, list[tuple[int, int, float]]] = {}
    for li, matches in enumerate(pairs_per_line):
        if not matches:
            continue
        matches.sort(key=lambda x: x[0])
        cluster = _cluster_line_matches(matches, transcript_words, gap_break_sec=2.2)
        orig_n = max(1, len(line_word_lists[li]))
        mean_sim = sum(x[2] for x in cluster) / len(cluster)
        mean_energy = (sum(tw_energy[x[1]] for x in cluster) / len(cluster)) if has_rms else 1.0
        ok = (
            (len(cluster) >= 2 and mean_sim >= 0.48)
            or (len(cluster) / orig_n >= 0.30 and mean_sim >= 0.45)
            or (orig_n <= 3 and len(cluster) >= 1 and mean_sim >= 0.55)
        )
        if has_rms and mean_energy < 0.25:
            ok = False
        if ok:
            matched_clusters[li] = cluster
            for _, ti, _ in cluster:
                consumed_trans.add(ti)

    matched_indices = sorted(matched_clusters.keys())
    placed: dict[int, list[dict[str, Any]]] = {}

    for pos_idx, li in enumerate(matched_indices):
        orig_words = line_word_lists[li]
        cluster = matched_clusters[li]
        prev_bound = (
            placed[matched_indices[pos_idx - 1]][-1]["end"] + 0.02
            if pos_idx > 0
            else 0.0
        )
        next_bound = (
            float(transcript_words[matched_clusters[matched_indices[pos_idx + 1]][0][1]]["start"]) - 0.02
            if pos_idx + 1 < len(matched_indices)
            else total_duration
        )

        anchor_map = {wi: transcript_words[ti] for wi, ti, _ in cluster}
        sorted_anchors = sorted(anchor_map.items(), key=lambda kv: kv[0])

        # Compute local seconds/word rate from anchors inside this line
        if len(sorted_anchors) >= 2:
            a0_i, a0 = sorted_anchors[0]
            a1_i, a1 = sorted_anchors[-1]
            span_words = max(1, a1_i - a0_i)
            local_wps = min(0.32, max(0.12, (float(a1["end"]) - float(a0["start"])) / span_words))
        else:
            only = sorted_anchors[0][1]
            local_wps = min(0.28, max(0.14, float(only["end"]) - float(only["start"])))

        line_words: list[dict[str, Any]] = [{} for _ in orig_words]
        for wi, tw in sorted_anchors:
            s = max(prev_bound, min(total_duration - 0.06, float(tw["start"])))
            e = max(s + 0.06, min(total_duration, float(tw["end"])))
            line_words[wi] = {"text": orig_words[wi], "start": round(s, 3), "end": round(e, 3)}

        first_wi = sorted_anchors[0][0]
        last_wi = sorted_anchors[-1][0]

        # Leading words before first anchor
        if first_wi > 0:
            first_start = line_words[first_wi]["start"]
            est_start = max(prev_bound, first_start - first_wi * min(0.24, local_wps))
            v_start, _ = find_vocal_bounds(vocal_rms, est_start, first_start, frame_sec=frame_sec, pad_sec=0.12)
            lead_start = max(prev_bound, min(first_start - 0.06 * first_wi, max(est_start, v_start)))
            lead_dist = _distribute_words(orig_words[:first_wi], lead_start, first_start)
            for k, dw in enumerate(lead_dist):
                line_words[k] = dw

        # Interpolate gaps between consecutive anchors
        for k in range(len(sorted_anchors) - 1):
            w0 = sorted_anchors[k][0]
            w1 = sorted_anchors[k + 1][0]
            if w1 - w0 > 1:
                g_start = line_words[w0]["end"]
                g_end = max(g_start + 0.06 * (w1 - w0 - 1), line_words[w1]["start"])
                mid_dist = _distribute_words(orig_words[w0 + 1:w1], g_start, g_end)
                for off, dw in enumerate(mid_dist):
                    line_words[w0 + 1 + off] = dw

        # Trailing words after last anchor
        if last_wi < len(orig_words) - 1:
            rem_count = len(orig_words) - 1 - last_wi
            last_end = line_words[last_wi]["end"]
            est_end = min(next_bound, total_duration, last_end + rem_count * min(0.25, local_wps))
            _, v_end = find_vocal_bounds(vocal_rms, last_end, est_end, frame_sec=frame_sec, pad_sec=0.15)
            trail_end = min(next_bound, total_duration, max(last_end + 0.06 * rem_count, min(est_end, v_end)))
            trail_dist = _distribute_words(orig_words[last_wi + 1:], last_end, trail_end)
            for off, dw in enumerate(trail_dist):
                line_words[last_wi + 1 + off] = dw

        placed[li] = line_words

    # Second pass: place unmatched lines ONLY over genuine active unconsumed vocal bursts
    skipped_lines = 0
    cursor = 0
    while cursor < len(lines):
        if cursor in placed:
            cursor += 1
            continue
        run_start = cursor
        while cursor < len(lines) and cursor not in placed:
            cursor += 1
        run_end = cursor  # [run_start .. run_end - 1]
        run_indices = list(range(run_start, run_end))

        gap_start = placed[run_start - 1][-1]["end"] + 0.05 if run_start > 0 and (run_start - 1) in placed else 0.05
        gap_end = placed[run_end][0]["start"] - 0.05 if run_end < len(lines) and run_end in placed else total_duration - 0.05

        if gap_end - gap_start < 0.45:
            skipped_lines += len(run_indices)
            continue

        # Check unconsumed transcript words inside [gap_start, gap_end]
        free_tw = [
            tw for ti, tw in enumerate(transcript_words)
            if ti not in consumed_trans and float(tw["start"]) >= gap_start - 0.15 and float(tw["end"]) <= gap_end + 0.15
        ]
        burst = find_active_vocal_burst(vocal_rms, gap_start, gap_end, frame_sec=frame_sec, min_dur=0.45)
        span: tuple[float, float] | None = None
        if len(free_tw) >= 2:
            s_tw = max(gap_start, float(free_tw[0]["start"]))
            e_tw = min(gap_end, float(free_tw[-1]["end"]))
            if e_tw - s_tw >= 0.45:
                span = (s_tw, e_tw)
        if span is None and burst is not None:
            span = burst

        if span is None:
            skipped_lines += len(run_indices)
            continue

        b_start, b_end = span
        # Fit as many consecutive unmatched lines as fit reasonably (>= 0.8s each, at least 1)
        max_fit = min(len(run_indices), max(1, int((b_end - b_start) / 0.85)))
        fit_indices = run_indices[:max_fit]
        skipped_lines += len(run_indices) - len(fit_indices)

        fit_weights = [max(1.0, sum(_word_weight(w) for w in line_word_lists[idx])) for idx in fit_indices]
        tot_wt = max(1e-6, sum(fit_weights))
        pos_t = b_start
        for k, idx in enumerate(fit_indices):
            frac = fit_weights[k] / tot_wt
            l_end = b_end if k == len(fit_indices) - 1 else min(b_end, pos_t + (b_end - b_start) * frac)
            placed[idx] = _distribute_words(line_word_lists[idx], pos_t, max(pos_t + 0.12, l_end - 0.04))
            pos_t = l_end

    # Final chronological clamp & sanitization
    aligned: list[dict[str, Any]] = []
    time_cursor = 0.0
    for li in sorted(placed.keys()):
        item = lines[li]
        clean_words: list[dict[str, Any]] = []
        for w in placed[li]:
            s = max(time_cursor, min(total_duration - 0.06, float(w["start"])))
            e = max(s + 0.06, min(total_duration, float(w["end"])))
            if e - s > 1.6:
                e = min(total_duration, s + min(1.2, 0.35 + 0.08 * len(w["text"])))
            time_cursor = e
            clean_words.append({"text": w["text"], "start": round(s, 3), "end": round(e, 3)})
        if not clean_words:
            continue
        aligned.append({
            "text": item["text"],
            "section": item.get("section", ""),
            "pause_before": bool(item.get("pause_before", False)),
            "start": clean_words[0]["start"],
            "end": clean_words[-1]["end"],
            "words": clean_words,
        })

    for i, row in enumerate(aligned):
        desired_end = min(total_duration, row["end"] + 0.20)
        if i + 1 < len(aligned):
            desired_end = min(desired_end, max(row["words"][-1]["end"], aligned[i + 1]["start"] - 0.04))
        row["end"] = round(max(row["start"] + 0.08, desired_end), 3)

    return aligned, skipped_lines


def _clean_for_align(line_text: str) -> str:
    cleaned = _PARENS_RE.sub(" ", line_text)
    cleaned = re.sub(r"\.\.\.+", " ", cleaned)
    cleaned = re.sub(r"\s+", " ", cleaned).strip()
    return cleaned or line_text.strip()


def _legacy_align_fallback(
    model: Any,
    samples_16k: np.ndarray,
    lines: list[dict[str, Any]],
    lang: str | None,
    total_duration: float,
    vocal_rms: np.ndarray | None,
) -> list[dict[str, Any]]:
    joined_text = "\n".join(_clean_for_align(item["text"]) for item in lines)
    result = model.align(
        samples_16k,
        joined_text,
        language=lang,
        original_split=True,
        vad=False,
        regroup=False,
        suppress_silence=True,
    )
    segments = list(getattr(result, "segments", []) or [])
    if len(segments) != len(lines):
        return []
    aligned: list[dict[str, Any]] = []
    cursor = 0.0
    for item, seg in zip(lines, segments):
        orig_words = item["text"].split()
        seg_words = list(getattr(seg, "words", []) or [])
        if not seg_words:
            continue
        s0 = max(cursor, float(seg_words[0].start))
        # Clip intra-segment gaps > 2.2s to avoid stretching a phrase across instrumental breaks
        clipped_end = s0
        for wi, w in enumerate(seg_words):
            ws = max(clipped_end, float(w.start))
            we = max(ws + 0.06, float(w.end))
            if wi > 0 and ws - float(seg_words[wi - 1].end) > 2.2:
                break
            clipped_end = we
        v_s, v_e = find_vocal_bounds(vocal_rms, s0, clipped_end, pad_sec=0.18)
        l_start = max(cursor, min(clipped_end - 0.1, max(s0, v_s)))
        l_end = max(l_start + 0.12, min(total_duration, max(l_start + 0.12, min(clipped_end, v_e))))
        if len(seg_words) == len(orig_words) and l_end <= clipped_end + 0.05:
            words_out = []
            w_cur = l_start
            for ow, sw in zip(orig_words, seg_words):
                ws = max(w_cur, min(l_end - 0.06, float(sw.start)))
                we = max(ws + 0.06, min(l_end, float(sw.end)))
                w_cur = we
                words_out.append({"text": ow, "start": round(ws, 3), "end": round(we, 3)})
        else:
            words_out = _distribute_words(orig_words, l_start, l_end)
        cursor = words_out[-1]["end"]
        aligned.append({
            "text": item["text"],
            "section": item.get("section", ""),
            "pause_before": bool(item.get("pause_before", False)),
            "start": words_out[0]["start"],
            "end": words_out[-1]["end"],
            "words": words_out,
        })
    return aligned


def align_lyrics(
    audio_path: str | Path,
    lyrics: str,
    ffmpeg: str,
    vocal_language: str = "vi",
    model_name: str = "auto",
    device: str = "auto",
    lyrics_mode: str = "matched",
    separate_vocals: bool = True,
) -> dict[str, Any]:
    from app.karaoke import parse_lyric_lines
    import stable_whisper
    import torch

    mode = "transcribed" if str(lyrics_mode or "").lower() == "transcribed" else "matched"
    lines, _ = parse_lyric_lines(lyrics)
    if not lines and mode != "transcribed":
        return {"engine": "none", "total_duration": 0.0, "lines": [], "total_lines": 0, "skipped_lines": 0}

    lang = None if vocal_language in ("", "auto", "unknown") else vocal_language
    audio_p = Path(audio_path)

    if separate_vocals:
        samples, total_duration, used_demucs = separate_vocals_hdemucs(ffmpeg, audio_p, device=device)
    else:
        samples, total_duration = _extract_vocal_pcm(ffmpeg, audio_p)
        used_demucs = False

    if len(samples) < 1600:
        return {
            "engine": "fallback_no_speech",
            "total_duration": total_duration,
            "lines": [],
            "total_lines": len(lines),
            "skipped_lines": len(lines),
        }

    vocal_rms = compute_vocal_rms(samples, frame_ms=20)
    req_dev = str(device or "auto").lower()
    effective_dev = "cpu" if (req_dev == "cpu" or not torch.cuda.is_available()) else "cuda"
    chosen = ("turbo" if effective_dev != "cpu" else "small") if (not model_name or model_name == "auto") else model_name

    attempts: list[tuple[str, str]] = [(chosen, effective_dev)]
    if effective_dev != "cpu":
        attempts.append((chosen, "cpu"))
    if ("small", "cpu") not in attempts:
        attempts.append(("small", "cpu"))

    prefix = "hdemucs+" if used_demucs else ""
    last_err: Exception | None = None
    for m_name, dev in attempts:
        model = None
        try:
            model = stable_whisper.load_model(m_name, device=dev)
            tr_res = model.transcribe(samples, language=lang, word_timestamps=True, vad=False)
            _, tr_segs_raw = _transcript_words_from_result(tr_res)
            tr_words, tr_segs = _filter_hallucinated_segments(tr_segs_raw, vocal_rms)

            if mode == "transcribed" and tr_segs:
                out_lines = [
                    {
                        "text": seg["text"],
                        "section": "",
                        "pause_before": False,
                        "start": seg["start"],
                        "end": seg["end"],
                        "words": seg["words"],
                    }
                    for seg in tr_segs
                ]
                return {
                    "engine": f"{prefix}whisper-{m_name}",
                    "lyrics_mode": mode,
                    "total_duration": total_duration,
                    "total_lines": len(out_lines),
                    "skipped_lines": 0,
                    "lines": out_lines,
                }

            aligned, skipped = align_lines_to_transcript(lines, tr_words, vocal_rms, total_duration)
            if len(aligned) >= max(1, len(lines) // 4):
                return {
                    "engine": f"{prefix}whisper-{m_name}",
                    "lyrics_mode": mode,
                    "total_duration": total_duration,
                    "total_lines": len(lines),
                    "skipped_lines": skipped,
                    "lines": aligned,
                }

            legacy = _legacy_align_fallback(model, samples, lines, lang, total_duration, vocal_rms)
            if legacy:
                return {
                    "engine": f"{prefix}whisper-{m_name}-dtw",
                    "lyrics_mode": mode,
                    "total_duration": total_duration,
                    "total_lines": len(lines),
                    "skipped_lines": max(0, len(lines) - len(legacy)),
                    "lines": legacy,
                }

            return {
                "engine": "fallback_no_speech",
                "lyrics_mode": mode,
                "total_duration": total_duration,
                "total_lines": len(lines),
                "skipped_lines": len(lines),
                "lines": [],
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
        lyrics_mode=str(spec.get("lyrics_mode") or "matched"),
        separate_vocals=bool(spec.get("separate_vocals", True)),
    )
    print("ALIGN_JSON:" + json.dumps(out, ensure_ascii=False), flush=True)


if __name__ == "__main__":
    main()
