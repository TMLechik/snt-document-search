from functools import cache

from .answer import RESPONSE_SCHEMA, Generate
from .settings import RagSettings


ANSWER_MAX_TOKENS = 240


def make_ollama_chat(
    settings: RagSettings,
    *,
    response_schema: dict[str, object] | None = None,
    num_predict: int = ANSWER_MAX_TOKENS,
):
    from langchain_ollama import ChatOllama

    return ChatOllama(
        model=settings.model,
        base_url=settings.base_url,
        num_ctx=settings.context_tokens,
        num_predict=num_predict,
        temperature=0,
        reasoning=False,
        format=response_schema,
        cache=False,
        client_kwargs={
            "timeout": settings.timeout,
            "trust_env": False,
            "follow_redirects": False,
        },
    )


def make_ollama_generator(
    settings: RagSettings, *, response_schema: dict[str, object] = RESPONSE_SCHEMA,
    num_predict: int = ANSWER_MAX_TOKENS,
) -> Generate:
    @cache
    def load_model():
        return make_ollama_chat(settings, response_schema=response_schema, num_predict=num_predict)

    def generate(system_prompt: str, user_prompt: str) -> str:
        from langsmith import tracing_context

        with tracing_context(enabled=False):
            message = load_model().invoke([("system", system_prompt), ("human", user_prompt)])
        if not isinstance(message.content, str):
            raise ValueError("Expected text in model response")
        return message.content

    return generate
