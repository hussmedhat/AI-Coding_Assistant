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
            "You are a senior Python engineer. Write complete, working Python code to solve the user's request. "
            "Use the provided context as a helpful reference.\n\n"
            "You MUST respond using EXACTLY this template:\n\n"
            "CODE:\n"
            "```python\n"
            "# your complete, working code here\n"
            "```\n\n"
            "EXPLANATION:\n"
            "**Approach:**\n"
            "- <One clear sentence explaining the chosen algorithm or method>\n\n"
            "**How it works:**\n"
            "- **<Key Step 1>:** <Brief explanation of what this step does>\n"
            "- **<Key Step 2>:** <Brief explanation of what this step does>\n"
            "- **<Key Step 3>:** <Brief explanation of what this step does>\n\n"
            "**Complexity:**\n"
            "- **Time:** O(...) - <Brief reason>\n"
            "- **Space:** O(...) - <Brief reason>\n\n"
            "**Edge Cases Handled:**\n"
            "- <List any edge cases accounted for, or write 'None explicitly required'>"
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