# memory/conversation_memory.py

from collections import deque
from core.models import ConversationTurn


class ConversationMemory:
    def __init__(self, max_turns: int = 5):
        self.max_turns = max_turns
        self.history: deque = deque(maxlen=max_turns)
        self.preferences: dict = {}

    def add_turn(self, turn: ConversationTurn) -> None:
        self.history.append(turn)

    def update_preference(self, key: str, value: str) -> None:
        self.preferences[key] = value

    def get_context_string(self) -> str:
        parts = []

        if self.preferences:
            prefs = ", ".join(f"{k}: {v}" for k, v in self.preferences.items())
            parts.append(f"User preferences: {prefs}")

        for turn in self.history:
            parts.append(f"User: {turn.user_message}\nAssistant: {turn.assistant_response}")

        return "\n\n".join(parts)

    def clear(self) -> None:
        self.history.clear()
