"""Fast tests for artist metadata (ID3/RIFF/MP4) tagging — no model loading."""
from __future__ import annotations

import math
from pathlib import Path
import struct
import subprocess
import sys
from tempfile import TemporaryDirectory
import unittest
import wave

import imageio_ffmpeg

from app.vocal_controls import (
    ARTIST_TAG,
    apply_studio_mastering,
    encode_mp3,
    tag_media_file,
)

APP_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(APP_ROOT))


def _make_sample_wav(wav_path: Path, freq: float = 220.0, sec: float = 0.4) -> None:
    sr = 44100
    n = int(sr * sec)
    frames = [int(10000 * math.sin(2 * math.pi * freq * i / sr)) for i in range(n)]
    raw = b"".join(struct.pack("<hh", s, s) for s in frames)
    wav_path.parent.mkdir(parents=True, exist_ok=True)
    with wave.open(str(wav_path), "wb") as wf:
        wf.setparams((2, 2, sr, 0, "NONE", "not compressed"))
        wf.writeframes(raw)


def _read_artist(ffmpeg: str, path: Path) -> str | None:
    res = subprocess.run(
        [ffmpeg, "-v", "error", "-i", str(path), "-f", "ffmetadata", "-"],
        capture_output=True,
        text=True,
    )
    for line in res.stdout.splitlines():
        if line.startswith("artist="):
            return line[len("artist="):].strip()
    return None


class MetadataTagTests(unittest.TestCase):
    def setUp(self):
        self.tmp = TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.tmp_path = Path(self.tmp.name)
        self.ffmpeg = imageio_ffmpeg.get_ffmpeg_exe()

    def test_encode_mp3_writes_artist(self):
        wav = self.tmp_path / "src.wav"
        mp3 = self.tmp_path / "src.mp3"
        _make_sample_wav(wav)
        encode_mp3(self.ffmpeg, wav, mp3)
        self.assertTrue(mp3.is_file())
        self.assertEqual(_read_artist(self.ffmpeg, mp3), ARTIST_TAG)

    def test_mastering_writes_wav_artist(self):
        src = self.tmp_path / "src.wav"
        out = self.tmp_path / "mastered.wav"
        _make_sample_wav(src)
        apply_studio_mastering(self.ffmpeg, src, out, preset="studio_smooth")
        self.assertEqual(_read_artist(self.ffmpeg, out), ARTIST_TAG)

    def test_tag_media_file_wav_mp3_mp4(self):
        wav = self.tmp_path / "src.wav"
        _make_sample_wav(wav)

        mp3 = self.tmp_path / "src.mp3"
        encode_mp3(self.ffmpeg, wav, mp3)

        mp4 = self.tmp_path / "src.mp4"
        subprocess.run(
            [self.ffmpeg, "-y", "-v", "error",
             "-f", "lavfi", "-i", "color=c=black:s=64x64:d=0.2:r=10",
             "-f", "lavfi", "-i", "sine=frequency=440:duration=0.2",
             "-c:v", "mpeg4", "-pix_fmt", "yuv420p", "-c:a", "aac", str(mp4)],
            check=True, capture_output=True, text=True,
        )

        for path in (wav, mp3, mp4):
            tag_media_file(self.ffmpeg, path)
            self.assertEqual(_read_artist(self.ffmpeg, path), ARTIST_TAG, f"tag missing on {path.name}")


if __name__ == "__main__":
    unittest.main()
