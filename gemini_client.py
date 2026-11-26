from __future__ import annotations

import asyncio
import base64
import json
from pathlib import Path
import aiohttp
from aiohttp_socks import ProxyConnector


class GeminiQuotaError(RuntimeError):
    pass


class GeminiAPIError(RuntimeError):
    pass


def format_diarized_annotations(annotations: list[dict] | None, fallback_text: str) -> str:
    """Group consecutive speaker segments (`spk:0`, `spk:1`) into readable dialogue turns."""
    if not annotations:
        return fallback_text.strip()

    turns: list[tuple[str, list[str]]] = []
    speaker_map: dict[str, str] = {}

    for ann in annotations:
        seg_text = str(ann.get("text", "")).strip()
        if not seg_text:
            continue
        spk_raw = str(ann.get("speaker", "")).strip()
        if not spk_raw:
            return fallback_text.strip()
        if spk_raw not in speaker_map:
            speaker_map[spk_raw] = f"Спикер {len(speaker_map) + 1}"
        label = speaker_map[spk_raw]
        if turns and turns[-1][0] == label:
            turns[-1][1].append(seg_text)
        else:
            turns.append((label, [seg_text]))

    if not turns:
        return fallback_text.strip()
    return "\n\n".join(f"👤 <b>{label}:</b>\n{' '.join(parts)}" for label, parts in turns)


class GeminiVoiceAI:
    BASE_URL = "https://generativelanguage.googleapis.com"
    TRANSCRIBE_MODEL = "gemini-3.5-transcribe"
    SUMMARY_MODEL = "gemini-3.5-flash-lite"

    def __init__(self, api_key: str, timeout_sec: int = 90, proxy_url: str = "") -> None:
        self.api_key = api_key
        self.proxy_url = proxy_url.strip()
        self.timeout = aiohttp.ClientTimeout(total=timeout_sec)

    def _connector(self) -> ProxyConnector | None:
        return ProxyConnector.from_url(self.proxy_url, rdns=True) if self.proxy_url else None

    async def transcribe(self, audio_path: Path, *, mode: str = "smart", mime_type: str = "audio/mp3") -> str:
        raw_bytes = audio_path.read_bytes()
        if not raw_bytes:
            raise GeminiAPIError("Empty audio file")

        async with aiohttp.ClientSession(timeout=self.timeout, connector=self._connector()) as session:
            if len(raw_bytes) <= 8 * 1024 * 1024:
                audio_part = {
                    "type": "audio",
                    "data": base64.b64encode(raw_bytes).decode("ascii"),
                    "mime_type": mime_type,
                }
            else:
                file_uri, uploaded_mime = await self._upload_file(session, raw_bytes, mime_type)
                audio_part = {"type": "audio", "uri": file_uri, "mime_type": uploaded_mime}

            tc = (
                {"mode": {"type": "verbatim", "diarization_mode": "speaker"}}
                if mode == "diarized"
                else {"mode": "smart"}
            )
            payload = {
                "model": self.TRANSCRIBE_MODEL,
                "input": [audio_part],
                "generation_config": {"transcription_config": tc},
            }
            data = await self._post_with_retry(session, f"{self.BASE_URL}/v1beta/interactions", payload)

        full_text = ""
        annotations: list[dict] = []
        for step in data.get("steps", []):
            for item in step.get("content", []):
                if item.get("text"):
                    full_text += item["text"]
                if item.get("annotations"):
                    annotations.extend(item["annotations"])

        if mode == "diarized":
            return format_diarized_annotations(annotations, full_text)
        return full_text.strip()

    async def summarize_transcript(self, text: str) -> str:
        clipped = text.strip()[:24000]
        if not clipped:
            return ""
        prompt = (
            "Сделай очень краткую, чёткую выжимку этой расшифровки на языке оригинала.\n"
            "Формат:\n"
            "📌 Главная суть: 1–2 предложения\n"
            "🔹 Ключевые тезисы: до 4 коротких пунктов\n"
            "✅ Задачи / договорённости: (если есть, иначе пропусти этот блок)\n"
            "Без воды и вступлений.\n\n"
            f"Текст:\n{clipped}"
        )
        return await self._generate_text(prompt)

    async def summarize_chat(self, messages: list[dict]) -> str:
        lines = [f"{m['sender_name']}: {m['text']}" for m in messages]
        joined = "\n".join(lines)[-24000:]
        prompt = (
            "Сделай структурированное саммари переписки в групповом чате (на языке чата).\n"
            "Формат:\n"
            "📌 О чём спорили / обсуждали (2–4 короткие темы с именами)\n"
            "✅ Решения и задачи (если есть)\n"
            "🔥 Главный вывод (1 строка)\n"
            "Пиши предельно лаконично и по делу.\n\n"
            f"Сообщения:\n{joined}"
        )
        return await self._generate_text(prompt)

    async def _generate_text(self, prompt: str) -> str:
        payload = {"model": self.SUMMARY_MODEL, "input": prompt}
        async with aiohttp.ClientSession(timeout=self.timeout, connector=self._connector()) as session:
            data = await self._post_with_retry(session, f"{self.BASE_URL}/v1/interactions", payload)
        parts: list[str] = []
        for step in data.get("steps", []):
            for item in step.get("content", []):
                if item.get("text"):
                    parts.append(item["text"])
        return "".join(parts).strip()

    async def _post_with_retry(self, session: aiohttp.ClientSession, url: str, payload: dict, max_attempts: int = 3) -> dict:
        headers = {"x-goog-api-key": self.api_key, "Content-Type": "application/json"}
        last_err = ""
        for attempt in range(max_attempts):
            async with session.post(url, headers=headers, json=payload) as resp:
                body = await resp.text()
                if resp.status == 200:
                    return json.loads(body)
                last_err = f"HTTP {resp.status}: {body[:260]}"
                if resp.status == 429:
                    if "limit: 0" in body:
                        raise GeminiQuotaError(last_err)
                    if attempt + 1 < max_attempts:
                        await asyncio.sleep(2.0 * (attempt + 1))
                        continue
                    raise GeminiQuotaError(last_err)
                if resp.status >= 500 and attempt + 1 < max_attempts:
                    await asyncio.sleep(1.5 * (attempt + 1))
                    continue
                raise GeminiAPIError(last_err)
        raise GeminiAPIError(last_err)

    async def _upload_file(self, session: aiohttp.ClientSession, raw_bytes: bytes, mime_type: str) -> tuple[str, str]:
        start_headers = {
            "x-goog-api-key": self.api_key,
            "X-Goog-Upload-Protocol": "resumable",
            "X-Goog-Upload-Command": "start",
            "X-Goog-Upload-Header-Content-Length": str(len(raw_bytes)),
            "X-Goog-Upload-Header-Content-Type": mime_type,
            "Content-Type": "application/json",
        }
        async with session.post(
            f"{self.BASE_URL}/upload/v1beta/files",
            headers=start_headers,
            json={"file": {"display_name": "voice_audio"}},
        ) as r:
            if r.status >= 400:
                raise GeminiAPIError(f"Files API start error {r.status}: {await r.text()}")
            upload_url = r.headers.get("X-Goog-Upload-URL")
            if not upload_url:
                raise GeminiAPIError("Missing X-Goog-Upload-URL")

        up_headers = {
            "Content-Length": str(len(raw_bytes)),
            "X-Goog-Upload-Offset": "0",
            "X-Goog-Upload-Command": "upload, finalize",
        }
        async with session.post(upload_url, headers=up_headers, data=raw_bytes) as r2:
            body2 = await r2.text()
            if r2.status >= 400:
                raise GeminiAPIError(f"Files API upload error {r2.status}: {body2}")
            info = json.loads(body2)
            file_obj = info.get("file", info)
            return file_obj["uri"], file_obj.get("mimeType", mime_type)
