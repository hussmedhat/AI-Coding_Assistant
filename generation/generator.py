# generation/generator.py

import re
import logging

from llm.llm_client import LLMClient
from core.models import GeneratedCode


class CodeGenerator:
    def __init__(self, llm_client: LLMClient):
        self.llm_client = llm_client

    def generate(self, query: str, relevant_context: str, memory_context: str = "") -> GeneratedCode:
        system_prompt = (
                "You are a senior Python engineer. Write complete, working Python code that "
                "fulfills the user's request. Follow best practices, include comments, "
                "and handle errors where appropriate. Use the reference material as "
                "inspiration, not as something to copy verbatim — adapt it to what was "
                "actually asked.\n\n"
                "You MUST respond in EXACTLY this format, with no text before or after it:\n"
                "CODE:\n```python\n<the complete code, nothing else in this block>\n```\n"
                "EXPLANATION:\n<a well-formatted explanation using Markdown. Follow this "
                "exact structure:\n\n"
                "**Approach**\n"
                "A short sentence naming the algorithm/technique used and why it fits the request.\n\n"
                "**How it works**\n"
                "- 2-4 bullet points walking through the key steps or logic\n"
                "- Bold the important terms (e.g. **swap**, **base case**, **recursion**)\n\n"
                "**Complexity**\n"
                "- Time: O(...) — brief reason\n"
                "- Space: O(...) — brief reason\n\n"
                "**Edge cases handled**\n"
                "- Bullet list of edge cases / error handling the code accounts for "
                "(omit this section entirely if there are none)\n\n"
                "Rules: use plain Markdown only (bold, bullets, headers as shown above) — "
                "no code, no backtick-fenced blocks, and do not repeat the code itself. "
                "Explain the reasoning, not the syntax.>"
            )

        prompt_parts = []
        if memory_context:
            prompt_parts.append(f"Conversation context so far:\n{memory_context}\n")
        prompt_parts.append(f"Reference material:\n{relevant_context}\n")
        prompt_parts.append(f"User's request: {query}")

        full_prompt = "\n".join(prompt_parts)
        raw_response = self.llm_client.generate(prompt=full_prompt, system=system_prompt)
        return self._parse(raw_response)

    def _parse(self, raw_response: str) -> GeneratedCode:
        code_match = re.search(r"```(?:\w+)?\n(.*?)```", raw_response, re.DOTALL)
        explanation_match = re.search(r"EXPLANATION:\s*(.*)", raw_response, re.DOTALL)

        if not code_match:
            logging.warning(f"Model returned unparseable format: {raw_response[:200]!r}")
            return GeneratedCode(
                code="",
                language="python",
                explanation="The model didn't return a properly formatted response. Please try again.",
            )

        code = code_match.group(1).strip()
        explanation = explanation_match.group(1).strip() if explanation_match else ""
        explanation = re.sub(r"```.*?```", "", explanation, flags=re.DOTALL).strip()

        return GeneratedCode(code=code, language="python", explanation=explanation)