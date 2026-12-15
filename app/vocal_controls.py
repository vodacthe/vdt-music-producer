"""Vocal style/flow prompt builder and FFmpeg rubberband/mastering helpers."""
from __future__ import annotations

from datetime import datetime
from pathlib import Path
import shutil
import subprocess
import sys

DEFAULT_ARTIST = "VDT Music Producer"
DEFAULT_ALBUM = "VDT Music Producer"

GENDER_TAGS = {
    "male": "young male rapper",
    "female": "young female rapper",
    "duet": "male and female rap duet trading bars",
    "auto": "",
}

TONE_TAGS = {
    "deep_bass": "deep low resonant baritone voice, heavy chest tone",
    "warm_mid": "warm natural mid-range voice",
    "bright_high": "bright high crisp energetic voice, sharp diction",
    "aggressive": "gritty aggressive commanding battle-rap voice",
    "playful": "playful witty conversational vocal tone",
    "auto": "",
}

SPEED_TAGS = {
    "slow": "slow deliberate articulate rap flow, clear pauses between phrases",
    "medium": "confident mid-tempo conversational rap cadence",
    "fast": "energetic crisp fast rap flow",
    "double_time": "rapid double-time chopper rap flow",
    "auto": "",
}

CLARITY_TAGS = {
    "studio_clear": "silky smooth studio master, cohesive warm vocal-beat glue, subtle lush plate reverb on lead vocal, crisp natural intelligible pronunciation, balanced warm low-end, smooth polished transitions",
    "balanced": "polished commercial studio mix, warm glued lead vocals, rich stereo instrumentation",
    "raw_live": "raw energetic live battle-rap vocal punch, gritty analog presence",
}

MASTER_PRESETS = {
    "studio_smooth": "highpass=f=28:poles=2,equalizer=f=85:t=q:w=0.9:g=1.4,equalizer=f=290:t=q:w=1.2:g=-1.8,equalizer=f=4500:t=q:w=1.6:g=-2.2,equalizer=f=10500:t=q:w=0.8:g=1.5,acompressor=threshold=-16dB:ratio=2.4:attack=12:release=140:makeup=1.5:knee=6,extrastereo=m=1.08,loudnorm=I=-14:TP=-1.0:LRA=9",
    "warm_analog": "highpass=f=30:poles=2,equalizer=f=95:t=q:w=0.8:g=2.2,equalizer=f=320:t=q:w=1.1:g=-2.0,equalizer=f=3800:t=q:w=1.4:g=-3.0,equalizer=f=9500:t=q:w=0.9:g=0.8,acompressor=threshold=-18dB:ratio=2.8:attack=15:release=160:makeup=2.0:knee=7,extrastereo=m=1.05,loudnorm=I=-14:TP=-1.0:LRA=8",
    "club_punch": "highpass=f=26:poles=2,equalizer=f=68:t=q:w=0.9:g=2.8,equalizer=f=260:t=q:w=1.3:g=-2.2,equalizer=f=4800:t=q:w=1.6:g=-1.2,equalizer=f=11500:t=q:w=0.8:g=2.2,acompressor=threshold=-15dB:ratio=3.0:attack=8:release=110:makeup=2.0:knee=5,extrastereo=m=1.12,loudnorm=I=-12.5:TP=-1.0:LRA=7",
    "off": "",
}

ARTIST_TAG = "VDT Music Producer"


def _default_cover_path() -> Path | None:
    cands = [Path(__file__).resolve().parent / "static" / "logo.png"]
    if getattr(sys, "frozen", False):
        exe_dir = Path(sys.executable).resolve().parent
        cands.extend([
            exe_dir / "app" / "static" / "logo.png",
            Path(getattr(sys, "_MEIPASS", exe_dir)) / "app" / "static" / "logo.png",
        ])
    return next((p for p in cands if p.is_file()), None)


def infer_genre(caption: str = "") -> str:
    low = (caption or "").lower()
    if any(k in low for k in ("rap", "hip-hop", "hip hop", "trap", "boom bap", "boom-bap", "drill")):
        return "Hip-Hop/Rap"
    if any(k in low for k in ("lofi", "lo-fi", "chillhop")):
        return "Lo-Fi"
    if any(k in low for k in ("edm", "house", "techno", "synthwave", "trance", "dubstep")):
        return "Electronic"
    if any(k in low for k in ("rock", "metal", "punk", "grunge")):
        return "Rock"
    if any(k in low for k in ("pop", "ballad", "r&b", "soul")):
        return "Pop"
    return "AI Music"


def build_media_metadata(
    title: str = "",
    artist: str = DEFAULT_ARTIST,
    album: str = DEFAULT_ALBUM,
    caption: str = "",
    bpm: int | None = None,
    vocal_language: str = "",
    genre: str = "",
    lyrics: str = "",
    comment: str = "",
) -> dict[str, str]:
    clean_title = (title or "").strip() or "Untitled Track"
    clean_artist = (artist or "").strip() or DEFAULT_ARTIST
    clean_album = (album or "").strip() or DEFAULT_ALBUM
    clean_genre = (genre or "").strip() or infer_genre(caption)
    year = str(datetime.now().year)
    note = (comment or "").strip()
    if not note:
        parts = [DEFAULT_ARTIST]
        if bpm:
            parts.append(f"{int(bpm)} BPM")
        note = " | ".join(parts)

    meta: dict[str, str] = {
        "title": clean_title,
        "artist": clean_artist,
        "album_artist": clean_artist,
        "album": clean_album,
        "composer": clean_artist,
        "publisher": clean_artist,
        "genre": clean_genre,
        "date": year,
        "encoded_by": DEFAULT_ARTIST,
        "comment": note,
    }
    if bpm:
        meta["TBPM"] = str(int(bpm))
    if vocal_language and vocal_language.strip() not in ("", "unknown", "auto"):
        meta["language"] = vocal_language.strip()
    clean_lyrics = (lyrics or "").strip()
    if clean_lyrics and clean_lyrics != "[Instrumental]":
        meta["lyrics"] = clean_lyrics
    return meta


def metadata_ffmpeg_args(metadata: dict[str, str] | None, include_tbpm: bool = True) -> list[str]:
    args: list[str] = []
    for k, v in (metadata or {}).items():
        if not include_tbpm and k == "TBPM":
            continue
        if v is not None and str(v).strip():
            args.extend(["-metadata", f"{k}={v}"])
    return args


def tag_wav_metadata(
    ffmpeg: str,
    wav_path: Path,
    metadata: dict[str, str] | None,
) -> None:
    if not metadata:
        return
    tmp = wav_path.with_name(f".{wav_path.stem}.tag.tmp.wav")
    try:
        subprocess.run(
            [
                ffmpeg, "-y", "-v", "error", "-i", str(wav_path),
                "-c:a", "copy", "-write_id3v2", "1",
                *metadata_ffmpeg_args(metadata),
                str(tmp),
            ],
            check=True,
            capture_output=True,
            text=True,
        )
        tmp.replace(wav_path)
    finally:
        tmp.unlink(missing_ok=True)


def apply_studio_mastering(
    ffmpeg: str,
    src_wav: Path,
    dst_wav: Path,
    preset: str = "studio_smooth",
    metadata: dict[str, str] | None = None,
) -> None:
    if preset not in MASTER_PRESETS:
        raise ValueError(f"Unknown master preset: {preset}")
    flt = MASTER_PRESETS[preset]
    if not flt:
        if src_wav.resolve() != dst_wav.resolve():
            shutil.copy2(src_wav, dst_wav)
        if metadata:
            tag_wav_metadata(ffmpeg, dst_wav, metadata)
        return
    subprocess.run(
        [
            ffmpeg, "-y", "-v", "error", "-i", str(src_wav),
            "-filter:a", flt, "-ar", "48000", "-ac", "2", "-c:a", "pcm_s16le",
            "-write_id3v2", "1",
            *metadata_ffmpeg_args(metadata or build_media_metadata(title=dst_wav.stem)),
            str(dst_wav),
        ],
        check=True,
        capture_output=True,
        text=True,
    )


def build_styled_caption(
    base_caption: str,
    vocal_gender: str = "male",
    vocal_tone: str = "warm_mid",
    rap_speed: str = "medium",
    vocal_clarity: str = "studio_clear",
    vocal_custom: str = "",
    instrumental: bool = False,
) -> str:
    parts = [base_caption.strip()] if base_caption.strip() else []
    if not instrumental:
        for mapping, val in (
            (GENDER_TAGS, vocal_gender),
            (TONE_TAGS, vocal_tone),
            (SPEED_TAGS, rap_speed),
            (CLARITY_TAGS, vocal_clarity),
        ):
            tag = mapping.get(val, "")
            if tag:
                parts.append(tag)
        if vocal_custom and vocal_custom.strip():
            parts.append(vocal_custom.strip())
    return ", ".join(p for p in parts if p)


def apply_rubberband_wav(
    ffmpeg: str,
    src_wav: Path,
    dst_wav: Path,
    pitch_semitones: float = 0.0,
    speed_factor: float = 1.0,
) -> None:
    if not (-6.0 <= pitch_semitones <= 6.0):
        raise ValueError("pitch_semitones must be in [-6.0, 6.0]")
    if not (0.75 <= speed_factor <= 1.35):
        raise ValueError("speed_factor must be in [0.75, 1.35]")

    pitch_ratio = 2.0 ** (pitch_semitones / 12.0)
    flt = f"rubberband=tempo={speed_factor:.5f}:pitch={pitch_ratio:.6f}:formant=preserved"
    res = subprocess.run(
        [ffmpeg, "-y", "-v", "error", "-i", str(src_wav), "-filter:a", f"{flt}:pitchq=quality",
         "-metadata", f"artist={ARTIST_TAG}", str(dst_wav)],
        capture_output=True,
        text=True,
    )
    if res.returncode != 0:
        subprocess.run(
            [ffmpeg, "-y", "-v", "error", "-i", str(src_wav), "-filter:a", flt,
             "-metadata", f"artist={ARTIST_TAG}", str(dst_wav)],
            check=True,
            capture_output=True,
            text=True,
        )


def encode_mp3(
    ffmpeg: str,
    wav_path: Path,
    mp3_path: Path,
    metadata: dict[str, str] | None = None,
    cover_path: Path | None = None,
) -> None:
    meta = metadata or build_media_metadata(title=mp3_path.stem)
    meta_args = metadata_ffmpeg_args(meta)
    cover = cover_path if cover_path is not None else _default_cover_path()

    if cover is not None and cover.is_file():
        res = subprocess.run(
            [
                ffmpeg, "-y", "-v", "error",
                "-i", str(wav_path),
                "-i", str(cover),
                "-map", "0:a", "-map", "1:v",
                "-codec:a", "libmp3lame", "-b:a", "256k",
                "-c:v", "mjpeg", "-disposition:v:0", "attached_pic",
                "-metadata:s:v", "title=Cover", "-metadata:s:v", "comment=Cover (front)",
                "-id3v2_version", "3", "-write_id3v1", "1",
                *meta_args,
                str(mp3_path),
            ],
            capture_output=True,
            text=True,
        )
        if res.returncode == 0:
            return

    subprocess.run(
        [
            ffmpeg, "-y", "-v", "error", "-i", str(wav_path),
            "-codec:a", "libmp3lame", "-b:a", "256k",
            "-id3v2_version", "3", "-write_id3v1", "1",
            *meta_args,
            str(mp3_path),
        ],
        check=True,
        capture_output=True,
    )


def tag_media_file(
    ffmpeg: str,
    path: Path,
    artist: str = ARTIST_TAG,
    metadata: dict[str, str] | None = None,
) -> None:
    path = Path(path)
    ext = path.suffix.lower()
    meta = metadata or build_media_metadata(title=path.stem, artist=artist)
    extra: list[str] = []
    if ext == ".mp3":
        extra.extend(["-id3v2_version", "3", "-write_id3v1", "1"])
    elif ext == ".wav":
        extra.extend(["-write_id3v2", "1"])
    tmp = path.with_name(f".{path.name}.tagtmp{path.suffix}")
    try:
        subprocess.run(
            [
                ffmpeg, "-y", "-v", "error", "-i", str(path),
                "-map_metadata", "0", "-map", "0", "-c", "copy",
                *extra,
                *metadata_ffmpeg_args(meta, include_tbpm=(ext != ".mp4")),
                str(tmp),
            ],
            check=True,
            capture_output=True,
            text=True,
        )
        tmp.replace(path)
    finally:
        tmp.unlink(missing_ok=True)
