# explanation/explainer.py

from llm.llm_client import LLMClient


class CodeExplainer:
    def __init__(self, llm_client: LLMClient):
        self.llm_client = llm_client

    def explain(self, query: str, code: str = "", memory_context: str = "") -> str:
        system_prompt = (
            "You are an expert programming tutor. Your task is to break down the provided code "
            "step-by-step, explain it clearly, and directly answer the user's question.\n\n"
            "STRICT FORMATTING RULES:\n"
            "1. Break the code down into logical chunks (e.g., imports, functions, loops).\n"
            "2. For EACH chunk, you MUST use this EXACT structure:\n\n"
            "**[Short Title of the Chunk]**\n"
            "```python\n"
            "<the specific code snippet>\n"
            "```\n"
            "<Your explanation of what this snippet does, mentioning any bugs or bad practices.>\n\n"
            "3. Base your answer ONLY on the provided code. Do not invent missing code.\n"
            "4. Do NOT use Markdown headers (never start any text line with the # symbol)."
        )
        
        prompt_parts = []
        if memory_context:
            prompt_parts.append(f"Conversation context so far:\n{memory_context}\n")
        if code:
            prompt_parts.append(f"Code to explain:\n```\n{code}\n```\n")
        prompt_parts.append(f"User's question: {query}")

        full_prompt = "\n".join(prompt_parts)
        return self.llm_client.generate(prompt=full_prompt, system=system_prompt)
