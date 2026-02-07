import subprocess
import time


class TTS:
    def __init__(self, cooldown_s: float = 2.5, voice: str | None = None):
        self.cooldown_s = cooldown_s
        self.voice = voice
        self._last_spoken_at = 0.0
        self._last_text = ""

    def say(self, text: str):
        text = (text or "").strip()
        if not text:
            return

        now = time.time()
        if now - self._last_spoken_at < self.cooldown_s:
            return
        if text.lower() == self._last_text.lower():
            return

        self._last_spoken_at = now
        self._last_text = text

        cmd = ["say"]
        if self.voice:
            cmd += ["-v", self.voice]
        cmd += [text]
        subprocess.Popen(cmd)
