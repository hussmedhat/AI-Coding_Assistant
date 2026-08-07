# rag/relevance_checker.py

from llm.llm_client import LLMClient
from core.models import RetrievedDoc, RelevanceResult


class RelevanceChecker:
    def __init__(self, llm_client: LLMClient):
        self.llm_client = llm_client

    def check(self, query: str, docs: list[RetrievedDoc]) -> RelevanceResult:
        if not docs:
            return RelevanceResult(is_relevant=False, reasoning="No documents retrieved.")

        docs_text = "\n\n".join(
            f"--- Candidate {i+1} (score: {doc.score:.3f}) ---\n{doc.content}"
            for i, doc in enumerate(docs)
        )

        system_prompt = (
            "You are a relevance evaluator for a code-generation assistant. "
            "You will see a user's request and several candidate reference snippets. "
            "Decide if AT LEAST ONE candidate is genuinely useful as reference material "
            "for fulfilling the request. Ignore candidates that are off-topic or unrelated.\n\n"
            "Respond in EXACTLY this format, nothing else:\n"
            "RELEVANT: yes or no\n"
            "CONTEXT: <the useful content only, or NONE if not relevant>\n"
            "REASON: <one short sentence>"
        )

        prompt = f"User's request: {query}\n\nCandidates:\n{docs_text}"
        raw_response = self.llm_client.generate(prompt=prompt, system=system_prompt)
        return self._parse(raw_response)

    def _parse(self, raw_response: str) -> RelevanceResult:
        lines = raw_response.strip().split("\n")
        is_relevant = False
        context = ""
        reason = ""

        for line in lines:
            if line.upper().startswith("RELEVANT:"):
                is_relevant = "yes" in line.lower()
            elif line.upper().startswith("CONTEXT:"):
                context = line.split(":", 1)[1].strip()
            elif line.upper().startswith("REASON:"):
                reason = line.split(":", 1)[1].strip()

        if context.upper() == "NONE":
            context = ""

        return RelevanceResult(is_relevant=is_relevant, relevant_context=context, reasoning=reason)
