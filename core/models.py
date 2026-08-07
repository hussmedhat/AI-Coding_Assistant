# core/models.py

from dataclasses import dataclass
from enum import Enum


class Intent(Enum):
    EXPLAIN_CODE = "explain_code"
    GENERATE_CODE = "generate_code"


@dataclass
class ClassificationResult:
    intent: Intent
    confidence: float = 0.0


@dataclass
class RetrievedDoc:
    content: str
    metadata: dict
    score: float


@dataclass
class RelevanceResult:
    is_relevant: bool
    relevant_context: str = ""
    reasoning: str = ""


@dataclass
class ExecutionResult:
    stdout: str
    stderr: str
    success: bool


@dataclass
class GeneratedCode:
    code: str
    language: str = "python"
    explanation: str = ""


@dataclass
class ConversationTurn:
    user_message: str
    assistant_response: str
    intent: Intent = None
