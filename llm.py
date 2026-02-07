# /Users/ahmedhegab/cam-narrator/llm.py

import os
import time
import requests
import random
import re
from typing import Optional


class LLM:
    """
    Very small OpenAI-compatible chat client.
    Works with LocalAI, OpenAI, many gateways, etc.
    """

    def __init__(
        self,
        *,
        base_url: Optional[str] = None,
        api_key: Optional[str] = None,
        model: Optional[str] = None,
        timeout_s: float = 12.0,
        cooldown_s: float = 2.5,
    ):
        self.base_url = (base_url or os.getenv("LLM_BASE_URL") or "http://localhost:11434/v1").rstrip("/")
        self.api_key = api_key or os.getenv("LLM_API_KEY") or ""
        self.model = model or os.getenv("LLM_MODEL") or "qwen2.5:3b"
        self.timeout_s = timeout_s
        self.cooldown_s = cooldown_s

        self._last_call_at = 0.0
        self._last_event = ""
        self._last_reply = ""

        # Hard fallback lines (Egyptian mom vibe)
        self._fallback_pool = [
            "يا سلام… والمذاكرة قاعدة بتتفرج عليك.",
            "بتعمل إيه؟ طب افتح كتابك كده.",
            "هو الموبايل هيحل الواجب عنك؟",
            "ماشي… خلّيك كده، وهنشوف آخر اليوم.",
            "داخلين وخارجين… والكتاب لسه مقفول.",
            "بتقلب في الموبايل؟ اقلب على صفحة مذاكرتك.",
            "بتكتب؟ اكتب الواجب الأول وبعدين ابقى اكتب.",
            "بتكلم؟ خلّص بسرعة، الوقت مش بتاع مكالمات.",
        ]

    def _valid_mom_line(self, text: str) -> bool:
        t = (text or "").strip()
        if not t:
            return False

        # No English / latin letters
        if re.search(r"[A-Za-z]", t):
            return False

        # One sentence-ish: reject if too many punctuation breaks
        if t.count("\n") > 0:
            return False

        # Keep it short: roughly max 14 words
        words = [w for w in re.split(r"\s+", t) if w]
        if len(words) > 14:
            return False

        return True

    def _fallback(self) -> str:
        # Choose random but stable-ish
        return random.choice(self._fallback_pool)

    def generate_disappointed_mom(self, event_text: str) -> str:
        event_text = (event_text or "").strip()
        if not event_text:
            return ""

        now = time.time()
        if now - self._last_call_at < self.cooldown_s and event_text.lower() == self._last_event.lower():
            return self._last_reply

        system = (
            "انتي أم مصرية (عامية مصرية). "
            "نبرة كلامك: محبطة، ساخرة، وفيها اهتمام بس بتتريق شوية. "
            "خلي الرد قصير جداً: جملة واحدة، بحد أقصى 12-14 كلمة. "
            "ممنوع إنجليزي. ممنوع إيموجي. ممنوع شرح. "
            "قولي الجملة وبس."
        )

        # Few-shot examples (massive quality boost)
        examples = [
            {"role": "user", "content": "الحدث: حد دخل الأوضة.\nردّك كأم مصرية محبطة:"},
            {"role": "assistant", "content": "داخلين وخارجين… والكتاب لسه مقفول."},
            {"role": "user", "content": "الحدث: بتقلب في الموبايل.\nردّك كأم مصرية محبطة:"},
            {"role": "assistant", "content": "بتقلب؟ طب اقلب على صفحة مذاكرتك بقى."},
            {"role": "user", "content": "الحدث: بتكلم في التليفون.\nردّك كأم مصرية محبطة:"},
            {"role": "assistant", "content": "ماشي… خلّص بسرعة، الوقت مش بتاع مكالمات."},
            {"role": "user", "content": "الحدث: بتكتب على الموبايل.\nردّك كأم مصرية محبطة:"},
            {"role": "assistant", "content": "بتكتب؟ اكتب الواجب الأول وبعدين ابقى اكتب."},
        ]

        user = f"الحدث: {event_text}\nردّك كأم مصرية محبطة:"

        payload = {
            "model": self.model,
            "messages": [{"role": "system", "content": system}, *examples, {"role": "user", "content": user}],
            "temperature": 0.9,
            "max_tokens": 80,
        }

        headers = {"Content-Type": "application/json"}
        if self.api_key:
            headers["Authorization"] = f"Bearer {self.api_key}"

        try:
            r = requests.post(
                f"{self.base_url}/chat/completions",
                json=payload,
                headers=headers,
                timeout=self.timeout_s,
            )
            r.raise_for_status()
            data = r.json()
            text = data["choices"][0]["message"]["content"].strip()
        except Exception:
            text = self._fallback()

        # Guardrails: if model returns junk, use fallback
        if not self._valid_mom_line(text):
            text = self._fallback()

        self._last_call_at = now
        self._last_event = event_text
        self._last_reply = text
        return text
