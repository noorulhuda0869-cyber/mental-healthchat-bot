"""
utils.py — Helper Utilities for Serene Chatbot
================================================
Provides:
  - Session / conversation history management
  - Input validation and safety checks
  - Response formatting
  - Chat export (JSON + TXT)
  - Language detection hint
"""

import re
import json
import datetime
from typing import List, Dict, Optional


# ─── Safety ────────────────────────────────────────────────────────────────────

CRISIS_TRIGGERS = [
    r"\b(kill|hurt|harm)\s*(myself|me)\b",
    r"\b(want to|going to|thinking of)\s*(die|end it|disappear)\b",
    r"\bsuicid(e|al)\b",
    r"\bnobody (would|will) miss me\b",
    r"\bbetter off without me\b",
    r"\bcan't go on\b",
    r"\bdon't want to live\b",
    r"\bwish i (was|were) dead\b",
]

def contains_crisis_language(text: str) -> bool:
    """Returns True if text contains crisis/self-harm indicators."""
    text_lower = text.lower()
    return any(re.search(pattern, text_lower) for pattern in CRISIS_TRIGGERS)


def validate_input(text: str) -> dict:
    """
    Validate and sanitize user input.
    Returns dict with keys: valid (bool), sanitized (str), warning (str|None)
    """
    if not text or not text.strip():
        return {"valid": False, "sanitized": "", "warning": "empty"}

    # Strip HTML tags
    sanitized = re.sub(r"<[^>]+>", "", text)
    # Normalize whitespace
    sanitized = " ".join(sanitized.split())
    # Truncate if too long
    if len(sanitized) > 1000:
        sanitized = sanitized[:1000]

    return {
        "valid": True,
        "sanitized": sanitized,
        "warning": None
    }


# ─── Language detection ────────────────────────────────────────────────────────

URDU_PATTERN = re.compile(r"[\u0600-\u06FF]")

def detect_language(text: str) -> str:
    """Simple heuristic language detection: 'urdu' or 'english'."""
    urdu_chars = len(URDU_PATTERN.findall(text))
    return "urdu" if urdu_chars > len(text) * 0.2 else "english"


# ─── Conversation history ─────────────────────────────────────────────────────

class ConversationSession:
    """
    Manages a single user chat session.
    Stores message history and session metadata.
    """

    def __init__(self, session_id: str):
        self.session_id = session_id
        self.created_at = datetime.datetime.utcnow().isoformat()
        self.history: List[Dict] = []
        self.emotion_history: List[str] = []
        self.turn_count: int = 0

    def add_message(self, role: str, content: str,
                    emotion: Optional[str] = None,
                    intent: Optional[str] = None,
                    confidence: Optional[float] = None):
        """Append a message to history."""
        entry = {
            "id": self.turn_count,
            "role": role,           # "user" or "bot"
            "content": content,
            "timestamp": datetime.datetime.utcnow().isoformat(),
        }
        if emotion:
            entry["emotion"] = emotion
        if intent:
            entry["intent"] = intent
        if confidence is not None:
            entry["confidence"] = confidence

        self.history.append(entry)
        if emotion and role == "user":
            self.emotion_history.append(emotion)
        self.turn_count += 1

    def get_history(self) -> List[Dict]:
        return self.history

    def get_last_emotion(self) -> Optional[str]:
        return self.emotion_history[-1] if self.emotion_history else None

    def get_context_summary(self) -> str:
        """Return last 3 exchanges as a short context string."""
        recent = self.history[-6:]
        return " | ".join(
            f"[{m['role']}]: {m['content'][:60]}" for m in recent
        )

    def to_dict(self) -> dict:
        return {
            "session_id": self.session_id,
            "created_at": self.created_at,
            "turn_count": self.turn_count,
            "emotion_journey": self.emotion_history,
            "history": self.history,
        }

    def export_json(self) -> str:
        return json.dumps(self.to_dict(), ensure_ascii=False, indent=2)

    def export_txt(self) -> str:
        lines = [
            f"Serene Chat Export — {self.created_at}",
            f"Session ID: {self.session_id}",
            "=" * 50,
            ""
        ]
        for msg in self.history:
            speaker = "You" if msg["role"] == "user" else "Serene"
            ts = msg["timestamp"][11:16]  # HH:MM
            emotion_tag = f" [{msg['emotion']}]" if "emotion" in msg else ""
            lines.append(f"[{ts}] {speaker}{emotion_tag}: {msg['content']}")
        return "\n".join(lines)


# ─── In-memory session store ──────────────────────────────────────────────────

class SessionStore:
    """Simple in-memory store for active sessions."""

    def __init__(self):
        self._sessions: Dict[str, ConversationSession] = {}

    def get_or_create(self, session_id: str) -> ConversationSession:
        if session_id not in self._sessions:
            self._sessions[session_id] = ConversationSession(session_id)
        return self._sessions[session_id]

    def get(self, session_id: str) -> Optional[ConversationSession]:
        return self._sessions.get(session_id)

    def delete(self, session_id: str):
        self._sessions.pop(session_id, None)

    def count(self) -> int:
        return len(self._sessions)


# ─── Response enrichment ──────────────────────────────────────────────────────

EMOTION_EMOJIS = {
    "sad": "💙",
    "anxious": "🌿",
    "stressed": "🌱",
    "angry": "🔥",
    "happy": "🌟",
    "distressed": "💙",
    "lonely": "💙",
    "neutral": "✨",
}

def get_emotion_emoji(emotion: str) -> str:
    return EMOTION_EMOJIS.get(emotion, "💙")


def format_response(text: str, emotion: str) -> str:
    """Optionally enrich bot response (placeholder for future templating)."""
    return text


# ─── Timestamp ────────────────────────────────────────────────────────────────

def now_str() -> str:
    return datetime.datetime.now().strftime("%H:%M")
