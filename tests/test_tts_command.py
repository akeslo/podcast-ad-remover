"""The speech worker gets the same command line for every episode, so a process monitor can learn it once."""
import asyncio
import os
import sys
from unittest.mock import AsyncMock, patch

import pytest

from app.core import ai_services


@pytest.mark.parametrize("path", ["/data/podcasts/a/1/summary.mp3", "/data/podcasts/b/2/title_intro.mp3"])
def test_episode_path_goes_by_environment(path):
    seen = {}

    async def fake_exec(*argv, **kw):
        seen["argv"], seen["env"] = argv, kw.get("env")
        proc = AsyncMock()
        proc.communicate.return_value = (b"", b"")
        proc.returncode = 0
        return proc

    detector = ai_services.AdDetector.__new__(ai_services.AdDetector)
    detector._ensure_piper_model = AsyncMock()
    with patch.object(asyncio, "create_subprocess_exec", fake_exec):
        asyncio.run(detector.generate_audio("hello", path, model="en_US-amy-medium.onnx"))
    assert path not in " ".join(seen["argv"])
    assert seen["env"]["TTS_OUTPUT_PATH"] == path
    assert seen["argv"][0] == sys.executable and seen["argv"][1].endswith("tts_worker.py")


def test_worker_reads_the_environment(monkeypatch, tmp_path):
    from app.core import tts_worker
    monkeypatch.setenv("TTS_OUTPUT_PATH", str(tmp_path / "x.wav"))
    monkeypatch.setattr(sys, "argv", ["tts_worker.py", "--model", str(tmp_path / "missing.onnx")])
    with pytest.raises(SystemExit):
        tts_worker.main()  # stops at the missing model, after reading the path
