# classification/classifier.py

from llm.llm_client import LLMClient
from core.models import ClassificationResult, Intent


class IntentClassifier:
    def __init__(self, llm_client: LLMClient):
        self.llm_client = llm_client

    def classify(self, query: str) -> ClassificationResult:
        system_prompt = (
            "You are an intent classifier for a coding assistant. "
            "Classify the user's request into exactly one category:\n"
            "- explain_code: user wants an existing piece of code explained, "
            "walked through, or debugged conceptually.\n"
            "- generate_code: user wants new code written, a function/class/API/model built.\n\n"
            "Respond with ONLY one word: either 'explain_code' or 'generate_code'. "
            "No punctuation, no explanation, nothing else."
        )

        raw_response = self.llm_client.generate(prompt=query, system=system_prompt)
        cleaned = raw_response.strip().lower()

        intent = Intent.EXPLAIN_CODE if "explain" in cleaned else Intent.GENERATE_CODE
        return ClassificationResult(intent=intent)
