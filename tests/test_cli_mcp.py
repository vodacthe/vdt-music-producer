"""Tests for GPU/CPU auto-detection, headless CLI config flags, and stdio MCP server."""
from __future__ import annotations

import asyncio
import json
import math
import os
from pathlib import Path
import struct
import subprocess
import sys
from tempfile import TemporaryDirectory
import unittest
import wave

APP_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(APP_ROOT))


def _make_sample_wav(wav_path: Path, freq: float = 220.0, sec: float = 1.0) -> None:
    sr = 44100
    n = int(sr * sec)
    frames = [int(10000 * math.sin(2 * math.pi * freq * i / sr)) for i in range(n)]
    raw = b"".join(struct.pack("<hh", s, s) for s in frames)
    wav_path.parent.mkdir(parents=True, exist_ok=True)
    with wave.open(str(wav_path), "wb") as wf:
        wf.setparams((2, 2, sr, 0, "NONE", "not compressed"))
        wf.writeframes(raw)


class CliAndMcpTests(unittest.TestCase):
    def setUp(self):
        self.tmp = TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.tmp_path = Path(self.tmp.name)
        self.cfg_path = self.tmp_path / "config.json"
        self.out_dir = self.tmp_path / "music_out"
        self.out_dir.mkdir()
        os.environ["MUSIC_STUDIO_CONFIG_PATH"] = str(self.cfg_path)
        self.addCleanup(self._cleanup_env)

    def _cleanup_env(self):
        from app import config_store

        config_store.clear_runtime_overrides()
        os.environ.pop("MUSIC_STUDIO_CONFIG_PATH", None)

    def test_gpu_cpu_classification_and_profiles(self):
        from app import bootstrap

        self.assertEqual(bootstrap.classify_gpu_names(["NVIDIA GeForce RTX 4090"])["vendor"], "nvidia")
        self.assertEqual(bootstrap.classify_gpu_names(["AMD Radeon RX 9070 XT"])["vendor"], "amd")
        # Integrated AMD/Intel or empty display adapters must fall back to CPU safely.
        self.assertEqual(bootstrap.classify_gpu_names(["AMD Radeon(TM) Graphics"])["vendor"], "cpu")
        self.assertEqual(bootstrap.classify_gpu_names(["Intel(R) UHD Graphics 770"])["vendor"], "cpu")
        self.assertEqual(bootstrap.classify_gpu_names(["AMD Radeon RX 780M"])["vendor"], "cpu")
        self.assertEqual(bootstrap.classify_gpu_names([])["vendor"], "cpu")

        gpu_prof = bootstrap.recommended_profile(True)
        cpu_prof = bootstrap.recommended_profile(False)
        self.assertEqual(gpu_prof["device"], "cuda")
        self.assertEqual(gpu_prof["sampler_mode"], "heun")
        self.assertEqual(cpu_prof["device"], "cpu")
        self.assertEqual(cpu_prof["dit_config"], "acestep-v15-turbo")
        self.assertEqual(cpu_prof["lm_model"], "acestep-5Hz-lm-0.6B")
        self.assertEqual(cpu_prof["sampler_mode"], "euler")

    def test_cli_config_overrides_ephemeral_and_persisted(self):
        from app import cli_config, config_store

        # Persist initial key then verify ephemeral --openCodeKey "" overrides only in memory.
        parser = cli_config.argparse.ArgumentParser(add_help=False)
        cli_config.add_config_args(parser)

        args_save = parser.parse_args([
            "--openCodeKey", "sk-opencode-saved-1234",
            "--device", "cuda",
            "--save-config",
        ])
        cli_config.apply_from_args(args_save)
        saved_disk = json.loads(self.cfg_path.read_text(encoding="utf-8"))
        oc = next(p for p in saved_disk["providers"] if p["id"] == "opencode-go-chat")
        self.assertEqual(oc["api_key"], "sk-opencode-saved-1234")
        self.assertEqual(saved_disk["engine"]["device"], "cuda")

        args_empty = parser.parse_args([
            "--openCodeKey", "",
            "--device", "cpu",
            "--stream", "false",
            "--userAgent", "custom-headless/1.0",
        ])
        cli_config.apply_from_args(args_empty)
        eff = config_store.load_config()
        self.assertFalse(config_store.has_active_byom_key(eff))
        self.assertEqual(eff["engine"]["device"], "cpu")
        eff_oc = next(p for p in eff["providers"] if p["id"] == "opencode-go-chat")
        self.assertEqual(eff_oc["api_key"], "")
        self.assertFalse(eff_oc["stream"])
        self.assertEqual(eff_oc["user_agent"], "custom-headless/1.0")

        # Disk config stays untouched until --save-config is passed.
        still_disk = json.loads(self.cfg_path.read_text(encoding="utf-8"))
        self.assertEqual(still_disk["engine"]["device"], "cuda")

        # Custom --baseUrl + --apiKey creates active cli-byom provider.
        args_custom = parser.parse_args([
            "--baseUrl", "https://custom.example/v1",
            "--apiKey", "sk-custom-9999",
            "--apiStyle", "openai_responses",
            "--model", "gpt-custom",
            "--save-config",
        ])
        cli_config.apply_from_args(args_custom)
        eff2 = config_store.load_config()
        self.assertEqual(eff2["active_provider_id"], "cli-byom")
        self.assertTrue(config_store.has_active_byom_key(eff2))
        cli_p = config_store.get_provider("cli-byom")
        self.assertEqual(cli_p["api_style"], "openai_responses")
        self.assertEqual(cli_p["model"], "gpt-custom")

    def test_headless_cli_commands_and_json_output(self):
        track = self.out_dir / "cli-demo-92bpm"
        _make_sample_wav(track / "demo.wav")
        (track / "lyrics.txt").write_text("[verse]\nTest headless lyric\n", encoding="utf-8")

        base_flags = [
            "--configPath", str(self.cfg_path),
            "--outputDir", str(self.out_dir),
            "--acestepDir", str(self.tmp_path / "no_acestep"),
            "--openCodeKey", "",
            "--device", "cpu",
        ]
        st = subprocess.run(
            [sys.executable, str(APP_ROOT / "cli.py"), "status", *base_flags],
            cwd=str(APP_ROOT),
            capture_output=True,
            text=True,
            check=True,
        )
        st_data = json.loads(st.stdout)
        self.assertTrue(st_data["ok"])
        self.assertFalse(st_data["byom_configured"])
        self.assertEqual(st_data["config"]["engine"]["device"], "cpu")

        lib = subprocess.run(
            [sys.executable, str(APP_ROOT / "cli.py"), "library", *base_flags],
            cwd=str(APP_ROOT),
            capture_output=True,
            text=True,
            check=True,
        )
        lib_data = json.loads(lib.stdout)
        self.assertEqual(len(lib_data["tracks"]), 1)

        ret = subprocess.run(
            [sys.executable, str(APP_ROOT / "cli.py"), "retune", "--folder", "cli-demo-92bpm", "--file", "demo.wav", "--master", "studio_smooth", *base_flags],
            cwd=str(APP_ROOT),
            capture_output=True,
            text=True,
            check=True,
        )
        ret_data = json.loads(ret.stdout)
        self.assertTrue(ret_data["ok"])
        self.assertTrue(Path(ret_data["mp3_path"]).is_file())

        kar = subprocess.run(
            [sys.executable, str(APP_ROOT / "cli.py"), "karaoke", "--folder", "cli-demo-92bpm", "--file", "demo.wav", "--no-whisper", *base_flags],
            cwd=str(APP_ROOT),
            capture_output=True,
            text=True,
            check=True,
        )
        kar_data = json.loads(kar.stdout)
        self.assertTrue(kar_data["ok"])
        self.assertTrue(Path(kar_data["mp4_path"]).is_file())

    def test_stdio_mcp_server_works_without_studio_ai_key(self):
        from mcp import ClientSession, StdioServerParameters
        from mcp.client.stdio import stdio_client

        track = self.out_dir / "mcp-demo-100bpm"
        _make_sample_wav(track / "song.wav")
        (track / "lyrics.txt").write_text("[verse]\nChạy không cần key Studio\n", encoding="utf-8")

        async def _run():
            params = StdioServerParameters(
                command=sys.executable,
                args=[
                    str(APP_ROOT / "app" / "mcp_server.py"),
                    "--configPath", str(self.cfg_path),
                    "--outputDir", str(self.out_dir),
                    "--acestepDir", str(self.tmp_path / "no_acestep"),
                    "--openCodeKey", "",
                    "--xingChiKey", "",
                    "--device", "cpu",
                ],
                cwd=str(APP_ROOT),
            )
            async with stdio_client(params) as (read, write):
                async with ClientSession(read, write) as session:
                    await session.initialize()
                    tools_res = await session.list_tools()
                    names = {t.name for t in tools_res.tools}
                    for expected in (
                        "studio_status",
                        "studio_configure",
                        "studio_compose_lyrics",
                        "studio_generate_song",
                        "studio_retune_master",
                        "studio_export_karaoke",
                        "studio_list_tracks",
                    ):
                        self.assertIn(expected, names)

                    def _parse(call_res):
                        if getattr(call_res, "structuredContent", None):
                            return call_res.structuredContent
                        txt = "".join(getattr(c, "text", "") for c in call_res.content)
                        return json.loads(txt)

                    st = _parse(await session.call_tool("studio_status", {}))
                    self.assertTrue(st["ok"])
                    self.assertFalse(st["byom_configured"])

                    comp = _parse(await session.call_tool("studio_compose_lyrics", {"brief": "rap diss vui"}))
                    self.assertFalse(comp["ok"])
                    self.assertFalse(comp["byom_configured"])
                    self.assertIn("studio_generate_song", comp["hint"])

                    kar = _parse(await session.call_tool(
                        "studio_export_karaoke",
                        {"folder": "mcp-demo-100bpm", "filename": "song.wav", "use_whisper_align": False},
                    ))
                    self.assertTrue(kar["ok"])
                    self.assertTrue(Path(kar["mp4_path"]).is_file())

                    listed = _parse(await session.call_tool("studio_list_tracks", {"limit": 5}))
                    self.assertEqual(listed["count"], 1)

        asyncio.run(_run())


if __name__ == "__main__":
    unittest.main()
