"""API and security tests for Music Studio Standalone."""
from __future__ import annotations

import os
from pathlib import Path
import sys
from tempfile import TemporaryDirectory
import unittest

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))


class ApiTests(unittest.TestCase):
    def setUp(self):
        self.tmp = TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.tmp_path = Path(self.tmp.name)
        self.cfg_path = self.tmp_path / "config.json"
        self.out_dir = self.tmp_path / "music_out"
        self.out_dir.mkdir()
        os.environ["MUSIC_STUDIO_CONFIG_PATH"] = str(self.cfg_path)
        self.addCleanup(lambda: os.environ.pop("MUSIC_STUDIO_CONFIG_PATH", None))

        from fastapi.testclient import TestClient
        from app.main import app

        self.client = TestClient(app)
        self.client.put(
            "/api/config/engine",
            json={
                "output_dir": str(self.out_dir),
                "acestep_dir": str(self.tmp_path / "no_acestep"),
            },
        )

    def test_index_and_status(self):
        r = self.client.get("/")
        self.assertEqual(r.status_code, 200)
        self.assertIn("Music Producer", r.text)

        fav = self.client.get("/favicon.ico")
        self.assertEqual(fav.status_code, 200)
        logo = self.client.get("/static/logo.png")
        self.assertEqual(logo.status_code, 200)

        st = self.client.get("/api/setup/status")
        self.assertEqual(st.status_code, 200)
        self.assertIn("gpu_name", st.json())

    def test_provider_crud_preserves_and_masks_api_key(self):
        r = self.client.post("/api/providers", json={
            "name": "XingChi Custom",
            "base_url": "https://api.xingchi.ai/v1",
            "api_key": "sk-secret-99887766",
            "model": "gpt-5-mini",
            "api_style": "openai_responses",
            "stream": False,
            "user_agent": "opencode/1.0",
            "extra_headers": {"X-Test": "1"},
        })
        self.assertEqual(r.status_code, 200)
        p = r.json()["provider"]
        self.assertNotIn("api_key", p)
        self.assertTrue(p["has_api_key"])
        self.assertEqual(p["api_key_preview"], "sk-s...7766")
        self.assertFalse(p["stream"])
        self.assertEqual(p["api_style"], "openai_responses")
        self.assertEqual(p["user_agent"], "opencode/1.0")

        # Update without re-entering api_key should keep stored secret
        u = self.client.put(f"/api/providers/{p['id']}", json={
            "name": "XingChi Custom Edited",
            "base_url": "https://api.xingchi.ai/v1",
            "model": "gpt-5",
            "api_style": "anthropic_messages",
            "stream": True,
            "user_agent": "custom-agent/2.0",
        })
        self.assertEqual(u.status_code, 200)
        up = u.json()["provider"]
        self.assertTrue(up["has_api_key"])
        self.assertEqual(up["api_key_preview"], "sk-s...7766")
        self.assertEqual(up["api_style"], "anthropic_messages")
        self.assertTrue(up["stream"])
        self.assertEqual(up["user_agent"], "custom-agent/2.0")

    def test_library_and_path_traversal_blocked(self):
        track = self.out_dir / "demo-120bpm-abc"
        track.mkdir()
        (track / "demo.mp3").write_bytes(b"ID3test")
        (track / "lyrics.txt").write_text("hello", encoding="utf-8")

        lib = self.client.get("/api/library")
        self.assertEqual(lib.status_code, 200)
        self.assertEqual(len(lib.json()["tracks"]), 1)

        ok = self.client.get("/api/audio/demo-120bpm-abc/demo.mp3")
        self.assertEqual(ok.status_code, 200)

        bad = self.client.get("/api/audio/demo-120bpm-abc/..%5C..%5Cconfig.json")
        self.assertEqual(bad.status_code, 400)

    def test_test_draft_uses_unsaved_form_with_stored_key(self):
        from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
        import json, threading

        seen = {}

        class H(BaseHTTPRequestHandler):
            protocol_version = "HTTP/1.1"
            def log_message(self, *args):
                return
            def do_POST(self):
                n = int(self.headers.get("Content-Length", "0"))
                seen["path"] = self.path
                seen["ua"] = self.headers.get("User-Agent")
                seen["auth"] = self.headers.get("Authorization")
                seen["body"] = json.loads(self.rfile.read(n).decode())
                raw = json.dumps({"output_text": "OK"}).encode()
                self.send_response(200)
                self.send_header("Content-Type", "application/json")
                self.send_header("Content-Length", str(len(raw)))
                self.end_headers()
                self.wfile.write(raw)
                self.wfile.flush()

        srv = ThreadingHTTPServer(("127.0.0.1", 0), H)
        t = threading.Thread(target=srv.serve_forever, daemon=True)
        t.start()
        try:
            created = self.client.post("/api/providers", json={
                "name": "DraftCheck",
                "base_url": f"http://127.0.0.1:{srv.server_address[1]}/v1",
                "api_key": "sk-saved-12345",
                "model": "gpt-6.3-astra",
                "api_style": "openai_chat",
                "stream": True,
                "user_agent": "old-ua",
            }).json()["provider"]

            res = self.client.post("/api/providers/test-draft", json={
                "id": created["id"],
                "name": "DraftCheck",
                "base_url": f"http://127.0.0.1:{srv.server_address[1]}/v1",
                "api_key": "",
                "model": "gpt-6.3-astra",
                "api_style": "openai_responses",
                "stream": False,
                "user_agent": "opencode/2.0.22",
            })
            self.assertEqual(res.status_code, 200)
            body = res.json()
            self.assertTrue(body["ok"], msg=f"test-draft failed: {body}")
            self.assertEqual(seen["path"], "/v1/responses")
            self.assertEqual(seen["ua"], "opencode/2.0.22")
            self.assertEqual(seen["auth"], "Bearer sk-saved-12345")
            self.assertFalse(seen["body"]["stream"])
        finally:
            srv.shutdown()
            srv.server_close()

    def test_vocal_controls_and_retune_endpoint(self):
        import math, struct, wave
        from app import vocal_controls

        cap = vocal_controls.build_styled_caption(
            "boom bap 92 bpm",
            vocal_gender="female",
            vocal_tone="bright_high",
            rap_speed="slow",
            vocal_clarity="studio_clear",
            vocal_custom="husky voice",
        )
        self.assertIn("young female rapper", cap)
        self.assertIn("bright high crisp energetic voice", cap)
        self.assertIn("slow deliberate articulate rap flow", cap)
        self.assertIn("silky smooth studio master", cap)
        self.assertIn("husky voice", cap)

        inst = vocal_controls.build_styled_caption("boom bap", instrumental=True, vocal_gender="female")
        self.assertEqual(inst, "boom bap")

        track = self.out_dir / "tone-test-92bpm"
        track.mkdir()
        wav_in = track / "sample.wav"
        sr = 44100
        frames = [
            int(12000 * math.sin(2 * math.pi * 220 * i / sr))
            for i in range(sr)
        ]
        raw = b"".join(struct.pack("<hh", s, s) for s in frames)
        with wave.open(str(wav_in), "wb") as wf:
            wf.setparams((2, 2, sr, 0, "NONE", "not compressed"))
            wf.writeframes(raw)

        # Pure mastering path (no Rubberband)
        master_res = self.client.post("/api/audio/retune", json={
            "folder": "tone-test-92bpm",
            "filename": "sample.wav",
            "pitch_semitones": 0.0,
            "speed_factor": 1.0,
            "master_preset": "studio_smooth",
        })
        self.assertEqual(master_res.status_code, 200)
        m_body = master_res.json()
        self.assertTrue(m_body["ok"])
        m_wav = track / m_body["wav"]
        m_mp3 = track / m_body["mp3"]
        self.assertTrue(m_wav.is_file() and m_wav.stat().st_size > 10000)
        self.assertTrue(m_mp3.is_file() and m_mp3.stat().st_size > 2000)
        with wave.open(str(m_wav), "rb") as wf:
            self.assertEqual(wf.getframerate(), 48000)
            self.assertEqual(wf.getnchannels(), 2)
            self.assertAlmostEqual(wf.getnframes() / wf.getframerate(), 1.0, delta=0.12)

        # Combined Rubberband + Warm Analog mastering path
        res = self.client.post("/api/audio/retune", json={
            "folder": "tone-test-92bpm",
            "filename": "sample.wav",
            "pitch_semitones": -3.0,
            "speed_factor": 0.9,
            "master_preset": "warm_analog",
        })
        self.assertEqual(res.status_code, 200)
        body = res.json()
        self.assertTrue(body["ok"])
        out_wav = track / body["wav"]
        out_mp3 = track / body["mp3"]
        self.assertTrue(out_wav.is_file() and out_wav.stat().st_size > 10000)
        self.assertTrue(out_mp3.is_file() and out_mp3.stat().st_size > 2000)
        with wave.open(str(out_wav), "rb") as wf:
            dur = wf.getnframes() / wf.getframerate()
            self.assertAlmostEqual(dur, 1.0 / 0.9, delta=0.15)

        # Karaoke MP4 export endpoint + library + serving check
        (track / "lyrics.txt").write_text(
            "[intro]\n\n[verse]\nBoomer lên mic, cả team nghe đây\nMột phút nhạc căng, gửi thẳng lên mây\n\n[chorus]\nNhịp trap vang lên, bass đánh cực căng\n",
            encoding="utf-8",
        )
        k_res = self.client.post("/api/audio/karaoke", json={
            "folder": "tone-test-92bpm",
            "filename": "sample.wav",
        })
        self.assertEqual(k_res.status_code, 200)
        k_body = k_res.json()
        self.assertTrue(k_body["ok"])
        mp4_file = track / k_body["mp4"]
        self.assertTrue(mp4_file.is_file() and mp4_file.stat().st_size > 15000)

        import imageio_ffmpeg, subprocess
        ff = imageio_ffmpeg.get_ffmpeg_exe()
        for target_media in (m_mp3, m_wav, mp4_file):
            ffmeta = subprocess.check_output(
                [ff, "-v", "error", "-i", str(target_media), "-f", "ffmetadata", "-"],
                text=True,
                encoding="utf-8",
            )
            self.assertIn("artist=VDT Music Producer", ffmeta, msg=f"Missing artist in {target_media.name}")
            self.assertIn("album=VDT Music Producer", ffmeta, msg=f"Missing album in {target_media.name}")
            self.assertIn("title=", ffmeta, msg=f"Missing title in {target_media.name}")

        served = self.client.get(k_body["mp4_url"])
        self.assertEqual(served.status_code, 200)
        self.assertEqual(served.headers.get("content-type"), "video/mp4")

        lib = self.client.get("/api/library").json()
        item = next(t for t in lib["tracks"] if t["folder"] == "tone-test-92bpm")
        self.assertTrue(any(f["name"] == k_body["mp4"] for f in item["files"]))

        bad = self.client.post("/api/audio/retune", json={
            "folder": "../secret",
            "filename": "sample.wav",
            "pitch_semitones": 0.0,
            "speed_factor": 1.0,
            "master_preset": "studio_smooth",
        })
        self.assertEqual(bad.status_code, 400)

    def test_karaoke_ass_uses_aligned_word_timings_and_lead_in(self):
        from app.karaoke import build_karaoke_ass

        aligned = [
            {
                "text": "Boomer lên mic",
                "section": "VERSE",
                "start": 4.2,
                "end": 5.8,
                "words": [
                    {"text": "Boomer", "start": 4.2, "end": 4.7},
                    {"text": "lên", "start": 4.9, "end": 5.2},
                    {"text": "mic", "start": 5.25, "end": 5.65},
                ],
            },
            {
                "text": "Gửi thẳng lên mây",
                "section": "CHORUS",
                "start": 10.5,
                "end": 12.1,
                "words": [
                    {"text": "Gửi", "start": 10.5, "end": 10.8},
                    {"text": "thẳng", "start": 10.85, "end": 11.2},
                    {"text": "lên", "start": 11.2, "end": 11.45},
                    {"text": "mây", "start": 11.5, "end": 11.95},
                ],
            },
        ]
        ass = build_karaoke_ass(
            lyrics="",
            total_duration=20.0,
            active_start=0.5,
            active_end=19.0,
            title="Test",
            subtitle="94 BPM",
            aligned_lines=aligned,
        )
        self.assertIn("● ● ●", ass)
        self.assertIn("● ●", ass)
        self.assertIn("●", ass)
        self.assertNotIn(",Header,", ass)
        self.assertNotIn(",SubHeader,", ass)
        self.assertNotIn(",Section,", ass)
        self.assertNotIn("[VERSE]", ass)
        self.assertNotIn("[CHORUS]", ass)
        self.assertIn("0:00:02.20,0:00:06.10,KaraokeTop", ass)
        self.assertIn(r"{\pos(640,305)}{\k200}{\kf50}Boomer {\k20}{\kf30}lên {\k5}{\kf40}mic", ass)
        self.assertIn("0:00:08.50,0:00:12.40,KaraokeBot", ass)
        self.assertIn(r"{\pos(640,390)}{\k200}{\kf30}Gửi {\k5}{\kf35}thẳng {\kf25}lên {\k5}{\kf45}mây", ass)

        # Also verify fallback ASS omits header/section tags and source filtergraph uses #000000.
        ass_fb = build_karaoke_ass(
            lyrics="[intro]\n\n[verse]\nBoomer lên mic\n",
            total_duration=12.0,
            active_start=1.0,
            active_end=10.0,
            title="Should Hide Title",
            subtitle="Should Hide Subtitle",
            aligned_lines=None,
        )
        self.assertNotIn(",Header,", ass_fb)
        self.assertNotIn(",SubHeader,", ass_fb)
        self.assertNotIn(",Section,", ass_fb)
        self.assertNotIn("Should Hide", ass_fb)
        self.assertNotIn("[VERSE]", ass_fb)
        karaoke_src = (Path(__file__).resolve().parent.parent / "app" / "karaoke.py").read_text(encoding="utf-8")
        self.assertIn("color=c=#000000:s=1280x720", karaoke_src)

    def test_karaoke_anchor_alignment_handles_skips_beat_drops_and_offset(self):
        import numpy as np
        from app.align_worker import align_lines_to_transcript
        from app.karaoke import apply_sync_offset, build_lrc_text, parse_lyric_lines

        lyrics = (
            "[intro]\n"
            "(Đàn beat lên...)\n\n"
            "[verse]\n"
            "Boomer lên mic, ku Hải nghe đây\n"
            "Một phút diss vui, pro gửi ku ngay\n"
            "Thả gà cả ngày, thả hoài không tha\n"
            "Xoáy từng chữ một, nghe thật sâu\n"
        )
        lines, _ = parse_lyric_lines(lyrics)
        self.assertEqual(len(lines), 5)

        # Synthetic 30s track @ 50Hz vocal_rms (20ms frames):
        # - L0 (Đàn beat lên) sung at 1.2..2.2s, repeated adlib at 12.2..13.2s (must NOT span 10s gap!)
        # - L1 sung at 14.0..15.6s
        # - L2 completely skipped by AI (0 vocal energy between 15.6 and 16.0s)
        # - L3 sung at 16.2..18.0s
        # - L4 garbled in transcript (0 words match) but loud vocal burst at 20.0..22.0s
        rms = np.zeros(1500, dtype=np.float32)
        for s, e in ((1.2, 2.2), (12.2, 13.2), (14.0, 15.6), (16.2, 18.0), (20.0, 22.0)):
            rms[int(s / 0.02):int(e / 0.02)] = 0.25

        transcript_words = [
            {"text": "Đàn", "start": 1.2, "end": 1.5},
            {"text": "beat", "start": 1.55, "end": 1.85},
            {"text": "lên", "start": 1.9, "end": 2.2},
            {"text": "Đàn", "start": 12.2, "end": 12.5},
            {"text": "beat", "start": 12.55, "end": 12.85},
            {"text": "lên", "start": 12.9, "end": 13.2},
            {"text": "Boomer", "start": 14.0, "end": 14.3},
            {"text": "lên", "start": 14.35, "end": 14.55},
            {"text": "mic", "start": 14.6, "end": 14.85},
            {"text": "ku", "start": 14.9, "end": 15.05},
            {"text": "Hải", "start": 15.1, "end": 15.3},
            {"text": "nghe", "start": 15.35, "end": 15.5},
            {"text": "đây", "start": 15.52, "end": 15.65},
            {"text": "Thả", "start": 16.2, "end": 16.45},
            {"text": "gà", "start": 16.5, "end": 16.7},
            {"text": "cả", "start": 16.75, "end": 16.9},
            {"text": "ngày", "start": 16.95, "end": 17.2},
            {"text": "thả", "start": 17.25, "end": 17.45},
            {"text": "hoài", "start": 17.5, "end": 17.7},
            {"text": "không", "start": 17.75, "end": 17.9},
            {"text": "tha", "start": 17.92, "end": 18.08},
            {"text": "xyz", "start": 20.05, "end": 20.6},
            {"text": "qwe", "start": 21.1, "end": 21.95},
        ]

        aligned, skipped = align_lines_to_transcript(lines, transcript_words, rms, total_duration=30.0)
        self.assertEqual(skipped, 1)
        texts = [x["text"] for x in aligned]
        self.assertNotIn("Một phút diss vui, pro gửi ku ngay", texts)
        self.assertEqual(len(aligned), 4)
        # L0 must NOT stretch past beat drop
        self.assertLess(aligned[0]["end"], 3.0)
        # L1 and L3 must hit exact sung timestamps
        self.assertAlmostEqual(aligned[1]["start"], 14.0, delta=0.15)
        self.assertAlmostEqual(aligned[2]["start"], 16.2, delta=0.15)
        # L4 unmatched words rescued inside active burst 20.0..22.0s
        self.assertGreaterEqual(aligned[3]["start"], 19.9)
        self.assertLessEqual(aligned[3]["end"], 22.3)

        shifted = apply_sync_offset(aligned, 250, total_duration=30.0)
        self.assertAlmostEqual(shifted[1]["start"], aligned[1]["start"] + 0.25, delta=0.01)
        lrc = build_lrc_text(shifted, title="Demo Track")
        self.assertIn("[ti:Demo Track]", lrc)
        self.assertIn("[ar:VDT Music Producer]", lrc)
        self.assertIn("[00:14.25] Boomer lên mic, ku Hải nghe đây", lrc)

    def test_karaoke_prefers_loud_earliest_occurrence_and_filters_youtube_hallucinations(self):
        import numpy as np
        from app.align_worker import _filter_hallucinated_segments, align_lines_to_transcript, token_similarity
        from app.karaoke import parse_lyric_lines

        # "F1" must never false-match generic Vietnamese "không".
        self.assertLess(token_similarity("F1", "không"), 0.38)

        lyrics = (
            "[intro]\n"
            "(Đàn beat lên...)\n\n"
            "[verse]\n"
            "Nghe đồn Chân Gỗ bình luận rất hay\n"
            "Bóng đá gọi mày kìa, F1 xin nhường sân\n"
        )
        lines, _ = parse_lyric_lines(lyrics)

        # Synthetic 40s vocal_rms @ 50Hz: loud real vocal at 3.4..4.4s & 15.0..17.0s, soft bleed at 12.2..14.0s, silence after 18s.
        rms = np.zeros(2000, dtype=np.float32)
        rms[int(3.4 / 0.02):int(4.4 / 0.02)] = 0.14
        rms[int(12.2 / 0.02):int(14.0 / 0.02)] = 0.04
        rms[int(15.0 / 0.02):int(17.0 / 0.02)] = 0.16

        raw_segs = [
            {
                "text": "Đàn beat lên",
                "start": 3.43,
                "end": 4.44,
                "words": [
                    {"text": "Đàn", "start": 3.43, "end": 4.08, "prob": 0.9},
                    {"text": "beat", "start": 4.08, "end": 4.34, "prob": 0.9},
                    {"text": "lên", "start": 4.34, "end": 4.44, "prob": 0.9},
                ],
            },
            {
                "text": "Đàn beat lên",
                "start": 12.24,
                "end": 14.01,
                "words": [
                    {"text": "Đàn", "start": 12.24, "end": 13.06, "prob": 0.6},
                    {"text": "beat", "start": 13.24, "end": 13.96, "prob": 0.6},
                    {"text": "lên", "start": 13.96, "end": 14.01, "prob": 0.6},
                ],
            },
            {
                "text": "Nghe đồn Chân Gỗ bình luận rất hay",
                "start": 15.0,
                "end": 16.9,
                "words": [
                    {"text": "Nghe", "start": 15.0, "end": 15.2, "prob": 0.9},
                    {"text": "đồn", "start": 15.2, "end": 15.4, "prob": 0.9},
                    {"text": "Chân", "start": 15.4, "end": 15.65, "prob": 0.9},
                    {"text": "Gỗ", "start": 15.65, "end": 15.9, "prob": 0.9},
                    {"text": "bình", "start": 15.9, "end": 16.15, "prob": 0.9},
                    {"text": "luận", "start": 16.15, "end": 16.4, "prob": 0.9},
                    {"text": "rất", "start": 16.4, "end": 16.65, "prob": 0.9},
                    {"text": "hay", "start": 16.65, "end": 16.9, "prob": 0.9},
                ],
            },
            {
                "text": "Hãy subscribe cho kênh La La School Để không bỏ lỡ những video hấp dẫn",
                "start": 35.0,
                "end": 39.0,
                "words": [
                    {"text": "Hãy", "start": 35.0, "end": 35.2, "prob": 0.4},
                    {"text": "subscribe", "start": 35.2, "end": 35.6, "prob": 0.4},
                    {"text": "La", "start": 35.6, "end": 35.9, "prob": 0.4},
                    {"text": "School", "start": 36.0, "end": 36.5, "prob": 0.4},
                    {"text": "không", "start": 37.0, "end": 37.5, "prob": 0.4},
                ],
            },
        ]

        tr_words, tr_segs = _filter_hallucinated_segments(raw_segs, rms)
        self.assertEqual(len(tr_segs), 3)
        self.assertFalse(any("subscribe" in w["text"].lower() for w in tr_words))

        aligned, skipped = align_lines_to_transcript(lines, tr_words, rms, total_duration=40.0)
        self.assertEqual(skipped, 1)
        self.assertEqual(len(aligned), 2)
        self.assertAlmostEqual(aligned[0]["start"], 3.43, delta=0.1)
        self.assertLess(aligned[0]["end"], 5.0)
        self.assertAlmostEqual(aligned[1]["start"], 15.0, delta=0.1)


if __name__ == "__main__":
    unittest.main()
