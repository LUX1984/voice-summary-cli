from __future__ import annotations

import asyncio
from dataclasses import dataclass
import hashlib
import json
from pathlib import Path


class MediaError(RuntimeError):
    pass


@dataclass(frozen=True)
class AudioMeta:
    duration: float
    has_audio: bool


async def _run_cmd(args: list[str], timeout: int = 90) -> tuple[int, str, str]:
    proc = await asyncio.create_subprocess_exec(
        *args,
        stdout=asyncio.subprocess.PIPE,
        stderr=asyncio.subprocess.PIPE,
    )
    try:
        stdout_b, stderr_b = await asyncio.wait_for(proc.communicate(), timeout=timeout)
    except asyncio.TimeoutError:
        proc.kill()
        await proc.wait()
        raise MediaError("FFmpeg/FFprobe timeout")
    return (
        proc.returncode or 0,
        stdout_b.decode("utf-8", errors="replace"),
        stderr_b.decode("utf-8", errors="replace"),
    )


async def ffprobe_audio(path: Path) -> AudioMeta:
    rc, out, err = await _run_cmd(
        [
            "ffprobe",
            "-v",
            "quiet",
            "-print_format",
            "json",
            "-show_streams",
            "-show_format",
            str(path),
        ],
        timeout=25,
    )
    if rc != 0:
        raise MediaError(f"Не удалось прочитать медиафайл: {err[:180]}")
    try:
        data = json.loads(out)
    except json.JSONDecodeError as exc:
        raise MediaError(f"Повреждённый медиафайл: {exc}") from exc

    streams = data.get("streams", [])
    a_stream = next((s for s in streams if s.get("codec_type") == "audio"), None)
    if not a_stream:
        return AudioMeta(duration=0.0, has_audio=False)

    dur_raw = a_stream.get("duration") or (data.get("format") or {}).get("duration") or 0
    try:
        duration = float(dur_raw)
    except (TypeError, ValueError):
        duration = 0.0
    return AudioMeta(duration=duration, has_audio=True)


async def extract_audio_mp3(src_path: Path, out_mp3: Path) -> str:
    rc, _, err = await _run_cmd(
        [
            "ffmpeg",
            "-y",
            "-threads",
            "1",
            "-i",
            str(src_path),
            "-vn",
            "-ac",
            "1",
            "-ar",
            "16000",
            "-c:a",
            "libmp3lame",
            "-b:a",
            "32k",
            str(out_mp3),
        ],
        timeout=90,
    )
    if rc != 0 or not out_mp3.exists() or out_mp3.stat().st_size == 0:
        raise MediaError(f"Не удалось извлечь аудио: {err[-220:]}")
    return hashlib.sha256(out_mp3.read_bytes()).hexdigest()
