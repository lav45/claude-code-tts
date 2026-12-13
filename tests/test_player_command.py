"""An external player takes the daemon's audio through config, not through a shadowed paplay.

TTS Player (a desktop player with its own queue and history) used to put a script named paplay
first in the daemon's PATH. On a Mac the daemon looks for afplay first and never found it, and
the script read the current message id back from playback.json. config.json "player_command"
names the player, CLAUDE_TTS_MESSAGE_ID carries the id, and CLAUDE_TTS_PLAYER_URL lets the
hook's `speak` hand the message to the player's HTTP API instead of the daemon's queue.
"""

from __future__ import annotations

import http.server
import json
import os
import subprocess
import sys
import threading
from pathlib import Path
from unittest.mock import patch

import pytest

import claude_code_tts.audio as audio
import claude_code_tts.daemon as d
from claude_code_tts import msgqueue
from claude_code_tts.config import TTS_CONFIG_FILE


def write_config(raw: dict) -> None:
    TTS_CONFIG_FILE.parent.mkdir(parents=True, exist_ok=True)
    TTS_CONFIG_FILE.write_text(json.dumps(raw))


def test_player_command_wins_over_detection(monkeypatch) -> None:
    write_config({"player_command": ["tts-player", "sink"]})
    monkeypatch.setattr(audio.shutil, "which", lambda name: f"/usr/bin/{name}")
    assert audio.detect_player() == ["tts-player", "sink"]


def test_malformed_player_command_falls_back_to_detection(monkeypatch) -> None:
    monkeypatch.setattr(audio.shutil, "which", lambda name: "/usr/bin/paplay" if name == "paplay" else None)
    for bad in ("tts-player sink", [], ["tts-player", 1], [""]):
        write_config({"player_command": bad})
        assert audio.detect_player() == ["paplay"]
    write_config({})
    assert audio.detect_player() == ["paplay"]


def test_player_env_names_the_current_message(monkeypatch) -> None:
    monkeypatch.setenv("CLAUDE_TTS_MESSAGE_ID", "stale")
    assert d.player_env({"current_message": {"id": "abc123"}})["CLAUDE_TTS_MESSAGE_ID"] == "abc123"
    assert "CLAUDE_TTS_MESSAGE_ID" not in d.player_env({"current_message": None})
    assert "CLAUDE_TTS_MESSAGE_ID" not in d.player_env({})


def test_daemon_runs_the_player_with_the_message_id(tmp_path: Path) -> None:
    seen = tmp_path / "seen"
    player = tmp_path / "player"
    player.write_text(f'#!/bin/bash\necho "$CLAUDE_TTS_MESSAGE_ID ${{!#}}" > {seen}\n')
    player.chmod(0o755)
    wav = tmp_path / "s0.wav"
    wav.write_bytes(b"")
    state = {"paused": False, "audio_pid": None, "current_message": {"id": "abc123"}}
    with (
        patch.object(d, "detect_player", return_value=[str(player)]),
        patch.object(d, "read_playback_state", return_value=state),
        patch.object(d, "write_playback_state"),
    ):
        ok, killed, _ = d.daemon_play_audio(wav)
    assert (ok, killed) == (True, False)
    assert seen.read_text() == f"abc123 {wav}\n"


def _player(tmp_path: Path, status: int = 202):
    """An HTTP player on a free port that keeps what /speak got."""
    got: list[dict] = []

    class Handler(http.server.BaseHTTPRequestHandler):
        def do_POST(self):  # noqa: N802
            body = self.rfile.read(int(self.headers["Content-Length"]))
            got.append({"path": self.path, "type": self.headers["Content-Type"], "msg": json.loads(body)})
            self.send_response(status)
            self.end_headers()

        def log_message(self, *args):
            pass

    server = http.server.ThreadingHTTPServer(("127.0.0.1", 0), Handler)
    threading.Thread(target=server.serve_forever, daemon=True).start()
    return server, got


def test_player_url_sends_the_message_instead_of_the_queue(tmp_path: Path, monkeypatch) -> None:
    server, got = _player(tmp_path)
    try:
        monkeypatch.setattr(msgqueue, "PLAYER_URL", f"http://127.0.0.1:{server.server_port}")
        monkeypatch.setattr(msgqueue, "QUEUE_DIR", tmp_path / "queue")
        path, msg = msgqueue.write_message({"text": "hi", "session_id": "s"})
    finally:
        server.shutdown()
    assert got == [{"path": "/speak", "type": "application/json", "msg": msg}]
    assert (msg["text"], msg["session_id"], msg["v"]) == ("hi", "s", msgqueue.SCHEMA_VERSION)
    assert path.name == f"{msg['timestamp']:.6f}_{msg['id']}.json"
    assert not (tmp_path / "queue").exists()


def test_player_refusing_or_absent_is_an_oserror(tmp_path: Path, monkeypatch) -> None:
    server, _got = _player(tmp_path, status=400)
    try:
        monkeypatch.setattr(msgqueue, "PLAYER_URL", f"http://127.0.0.1:{server.server_port}")
        with pytest.raises(OSError):
            msgqueue.write_message({"text": "hi"})
    finally:
        server.shutdown()
    monkeypatch.setattr(msgqueue, "PLAYER_URL", f"http://127.0.0.1:{server.server_port}")
    with pytest.raises(msgqueue.PlayerUnreachable):
        msgqueue.write_message({"text": "hi"})


def test_player_url_follows_the_environment() -> None:
    code = "from claude_code_tts import msgqueue; print(f'{msgqueue.PLAYER_URL}|{msgqueue.QUEUE_DIR}')"
    env = {**os.environ, "CLAUDE_TTS_PLAYER_URL": "http://127.0.0.1:8737/"}
    out = subprocess.run([sys.executable, "-c", code], env=env, capture_output=True, text=True, check=True)
    queue = Path(os.environ["HOME"]) / ".claude-tts" / "queue"
    assert out.stdout.strip() == f"http://127.0.0.1:8737|{queue}"
    env.pop("CLAUDE_TTS_PLAYER_URL")
    out = subprocess.run([sys.executable, "-c", code], env=env, capture_output=True, text=True, check=True)
    assert out.stdout.strip() == f"|{queue}"
