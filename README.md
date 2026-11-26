# Voice Summary & Diarization CLI (Gemini 3.5 Transcribe + Flash-Lite)

Turn messy voice memos, forwarded calls, podcasts, or Telegram video circles into **clean formatted text** (filler words removed, self-corrections resolved), **speaker-diarized transcripts**, and **action-item TL;DRs** locally.

## 👉 Prefer zero setup inside Telegram?
Forward any voice note, video circle, or add the bot to a group chat (2 free runs, no forced channel subscriptions):  
➡️ **[Open @Good_4robot in Telegram](https://t.me/Good_4robot?start=github)**

## Quick Start
```bash
pip install -r requirements.txt
export GEMINI_API_KEY="your_api_key"
python cli_voice_summary.py meeting.mp3 --speakers --summary
```
