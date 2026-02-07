# /Users/ahmedhegab/cam-narrator/tts.py

from __future__ import annotations

import asyncio
import os
import subprocess
import tempfile
import time
from typing import Optional

try:
    import edge_tts  # type: ignore
except Exception:
    edge_tts = None  # We'll fallback to macOS "say"


class TTS:
    """
    TTS with Egyptian Arabic support via Microsoft Edge TTS (recommended).
    Falls back to macOS `say` if edge-tts isn't available.

    Env vars:
      - TTS_BACKEND: "edge" | "say" (default: "edge" if edge-tts installed else "say")
      - TTS_VOICE:   e.g. "ar-EG-SalmaNeural" or "ar-EG-ShakirNeural"
      - TTS_RATE:    e.g. "+10%" or "-10%" (edge only)
      - TTS_VOLUME:  e.g. "+0%" or "+10%" (edge only)
    """

    def __init__(self, cooldown_s: float = 2.5, voice: str | None = None):
        self.cooldown_s = cooldown_s
        self._last_spoken_at = 0.0
        self._last_text = ""

        self.backend = (os.getenv("TTS_BACKEND") or "").strip().lower()
        if not self.backend:
            self.backend = "edge" if edge_tts is not None else "say"

        # Default Egyptian Arabic neural voice (very good)
        self.voice = voice or os.getenv("TTS_VOICE") or "ar-EG-SalmaNeural"

        # Edge-only controls
        self.rate = os.getenv("TTS_RATE") or "+0%"
        self.volume = os.getenv("TTS_VOLUME") or "+0%"

        # For macOS `say` fallback we can optionally pick an Arabic voice
        self._say_voice = None  # lazily resolved

    def _cooldown_ok(self, text: str) -> bool:
        now = time.time()
        if now - self._last_spoken_at < self.cooldown_s:
            return False
        if text.lower() == self._last_text.lower():
            return False
        self._last_spoken_at = now
        self._last_text = text
        return True

    # -----------------------
    # Edge TTS implementation
    # -----------------------
    async def _edge_speak_async(self, text: str) -> None:
        """
        Generate an MP3 via edge-tts and play it via afplay (macOS).
        """
        # Create a temp mp3
        with tempfile.NamedTemporaryFile(suffix=".mp3", delete=False) as f:
            mp3_path = f.name

        try:
            communicate = edge_tts.Communicate(
                text=text,
                voice=self.voice,
                rate=self.rate,
                volume=self.volume,
            )
            await communicate.save(mp3_path)

            # Play audio (non-blocking)
            subprocess.Popen(["afplay", mp3_path])
        finally:
            # Best-effort cleanup after a short delay (afplay needs the file)
            # We avoid fancy scheduling; we just leave it sometimes if deletion fails.
            try:
                time.sleep(0.2)
                os.remove(mp3_path)
            except Exception:
                pass

    def _edge_speak(self, text: str) -> None:
        if edge_tts is None:
            raise RuntimeError("edge-tts is not installed")

        # Run the async generator safely from sync code
        try:
            asyncio.run(self._edge_speak_async(text))
        except RuntimeError:
            # If we're already in an event loop (rare), create a new loop explicitly
            loop = asyncio.new_event_loop()
            try:
                loop.run_until_complete(self._edge_speak_async(text))
            finally:
                loop.close()

    # -----------------------
    # macOS `say` fallback
    # -----------------------
    def _pick_arabic_say_voice(self) -> Optional[str]:
        """
        Best-effort: pick any Arabic-capable macOS voice (not Egyptian).
        """
        try:
            out = subprocess.check_output(["say", "-v", "?"], text=True, stderr=subprocess.DEVNULL)
            for line in out.splitlines():
                parts = line.split()
                if len(parts) >= 2:
                    name, locale = parts[0], parts[1]
                    if locale.startswith("ar_") or locale.startswith("ar-"):
                        return name
        except Exception:
            pass
        return None

    def _say_speak(self, text: str) -> None:
        if self._say_voice is None:
            # Only resolve once
            self._say_voice = self._pick_arabic_say_voice()

        cmd = ["say"]
        if self._say_voice:
            cmd += ["-v", self._say_voice]
        cmd += [text]

        # Ensure UTF-8 env
        env = dict(**{k: v for k, v in (os.environ or {}).items()})
        env["LANG"] = env.get("LANG", "en_US.UTF-8")
        env["LC_ALL"] = env.get("LC_ALL", env["LANG"])

        subprocess.Popen(cmd, env=env)

    # -----------------------
    # Public API
    # -----------------------
    def say(self, text: str) -> None:
        text = (text or "").strip()
        if not text:
            return
        if not self._cooldown_ok(text):
            return

        # Prefer Edge TTS for Egyptian dialect
        if self.backend == "edge":
            try:
                self._edge_speak(text)
                return
            except Exception:
                # If Edge fails for any reason, fall back to say
                pass

        self._say_speak(text)
