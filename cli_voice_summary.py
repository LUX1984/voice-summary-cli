#!/usr/bin/env python3
"""Open-source CLI: Smart voice/meeting transcription + speaker diarization + bullet summary via Gemini."""

from __future__ import annotations

import argparse
import asyncio
import os
from pathlib import Path
import tempfile

from gemini_client import GeminiVoiceAI
from media import extract_audio_mp3, ffprobe_audio


async def run_cli(args: argparse.Namespace) -> None:
    api_key = args.api_key or os.getenv("GEMINI_API_KEY", "").strip()
    if not api_key:
        raise SystemExit("Set GEMINI_API_KEY or pass --api-key")

    src = Path(args.input).resolve()
    if not src.exists():
        raise SystemExit(f"File not found: {src}")

    meta = await ffprobe_audio(src)
    if not meta.has_audio:
        raise SystemExit("No audio stream found.")

    ai = GeminiVoiceAI(api_key, proxy_url=os.getenv("GEMINI_PROXY_URL", ""))
    with tempfile.TemporaryDirectory() as td:
        mp3 = Path(td) / "audio.mp3"
        await extract_audio_mp3(src, mp3)
        mode = "diarized" if args.speakers else "smart"
        transcript = await ai.transcribe(mp3, mode=mode)
        print("=== TRANSCRIPT ===")
        print(transcript)
        if args.summary:
            print("\n=== SUMMARY ===")
            print(await ai.summarize_transcript(transcript))


def main() -> None:
    p = argparse.ArgumentParser(description="Smart voice/meeting transcription & TL;DR via Gemini")
    p.add_argument("input", help="Path to audio/video file (ogg, mp3, wav, mp4, etc.)")
    p.add_argument("--speakers", action="store_true", help="Enable speaker diarization")
    p.add_argument("--summary", action="store_true", help="Also generate structured bullet summary")
    p.add_argument("--api-key", help="Gemini API key")
    asyncio.run(run_cli(p.parse_args()))


if __name__ == "__main__":
    main()
