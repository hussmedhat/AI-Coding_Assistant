# explanation/explainer.py

from llm.llm_client import LLMClient


class CodeExplainer:
    def __init__(self, llm_client: LLMClient):
        self.llm_client = llm_client

    def explain(self, query: str, code: str = "", memory_context: str = "") -> str:
        system_prompt = (
            "You are an expert programming tutor. Explain code clearly and precisely. "
            "Break down what the code does, mention any bugs or bad practices if relevant, "
            "and keep the explanation focused on what the user actually asked. "
            "Do not invent code that wasn't given to you.\n\n"
            "FORMATTING RULE: Write your explanation as plain prose. If you need to quote "
            "any snippet, line, or fragment of code — including comments that start with # — "
            "you MUST wrap it in a triple-backtick fenced code block (```python ... ```). "
            "Never write a line starting with # outside of a fenced code block, since it will "
            "be misinterpreted as a markdown heading."
        )

        prompt_parts = []
        if memory_context:
            prompt_parts.append(f"Conversation context so far:\n{memory_context}\n")
        if code:
            prompt_parts.append(f"Code to explain:\n```\n{code}\n```\n")
        prompt_parts.append(f"User's question: {query}")

        full_prompt = "\n".join(prompt_parts)
        return self.llm_client.generate(prompt=full_prompt, system=system_prompt)
