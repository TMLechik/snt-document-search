from functools import cache

from .answer import RESPONSE_SCHEMA, Generate
from .settings import RagSettings


def make_ollama_generator(settings: RagSettings) -> Generate:
    @cache
    def load_model():
        from langchain_ollama import ChatOllama

        return ChatOllama(
            model=settings.model,
            base_url=settings.base_url,
            num_ctx=settings.context_tokens,
            num_predict=240,
            temperature=0,
            reasoning=False,
            format=RESPONSE_SCHEMA,
            cache=False,
            client_kwargs={
                "timeout": settings.timeout,
                "trust_env": False,
                "follow_redirects": False,
            },
        )

    def generate(system_prompt: str, user_prompt: str) -> str:
        from langsmith import tracing_context

        with tracing_context(enabled=False):
            message = load_model().invoke([("system", system_prompt), ("human", user_prompt)])
        if not isinstance(message.content, str):
            raise ValueError("Expected text in model response")
        return message.content

    return generate
