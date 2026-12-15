"""Vocal style/flow prompt builder and FFmpeg rubberband/mastering helpers."""
from __future__ import annotations

from pathlib import Path
import shutil
import subprocess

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


def apply_studio_mastering(
    ffmpeg: str,
    src_wav: Path,
    dst_wav: Path,
    preset: str = "studio_smooth",
) -> None:
    if preset not in MASTER_PRESETS:
        raise ValueError(f"Unknown master preset: {preset}")
    flt = MASTER_PRESETS[preset]
    if not flt:
        if src_wav.resolve() != dst_wav.resolve():
            shutil.copy2(src_wav, dst_wav)
        return
    subprocess.run(
        [
            ffmpeg, "-y", "-v", "error", "-i", str(src_wav),
            "-filter:a", flt, "-ar", "48000", "-ac", "2", "-c:a", "pcm_s16le",
            "-metadata", f"artist={ARTIST_TAG}",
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


def encode_mp3(ffmpeg: str, wav_path: Path, mp3_path: Path) -> None:
    subprocess.run(
        [ffmpeg, "-y", "-v", "error", "-i", str(wav_path), "-codec:a", "libmp3lame", "-b:a", "256k",
         "-id3v2_version", "3", "-metadata", f"artist={ARTIST_TAG}", str(mp3_path)],
        check=True,
        capture_output=True,
    )


def tag_media_file(ffmpeg: str, path: Path, artist: str = ARTIST_TAG) -> None:
    path = Path(path)
    tmp = path.with_name(f".{path.name}.tagtmp{path.suffix}")
    try:
        subprocess.run(
            [ffmpeg, "-y", "-v", "error", "-i", str(path),
             "-map_metadata", "0", "-map", "0", "-c", "copy",
             "-metadata", f"artist={artist}", str(tmp)],
            check=True,
            capture_output=True,
            text=True,
        )
        tmp.replace(path)
    finally:
        tmp.unlink(missing_ok=True)
