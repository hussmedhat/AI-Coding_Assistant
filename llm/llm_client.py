# llm/llm_client.py

from langchain_openai import ChatOpenAI
from langchain_core.messages import SystemMessage, HumanMessage


class LLMClient:
    def __init__(self, api_key: str, model: str = "openrouter/free"):
        self.model = ChatOpenAI(
            base_url="https://openrouter.ai/api/v1",
            api_key=api_key,
            model=model,
        )

    def generate(self, prompt: str, system: str = "") -> str:
        messages = []
        if system:
            messages.append(SystemMessage(content=system))
        messages.append(HumanMessage(content=prompt))

        response = self.model.invoke(messages)
        return response.content
