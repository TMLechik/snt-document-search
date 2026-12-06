import sys
from collections.abc import Iterator
from contextlib import contextmanager
from os import getenv

from langchain_core.runnables import RunnableConfig


@contextmanager
def langfuse_run(*, run_name: str = "snt-document-comparison") -> Iterator[RunnableConfig]:
    public_key = getenv("LANGFUSE_PUBLIC_KEY", "").strip()
    secret_key = getenv("LANGFUSE_SECRET_KEY", "").strip()
    if not public_key or not secret_key:
        raise ValueError("Для Langfuse задай LANGFUSE_PUBLIC_KEY и LANGFUSE_SECRET_KEY в окружении.")

    from langfuse import Langfuse
    from langfuse.langchain import CallbackHandler

    client = Langfuse(public_key=public_key, secret_key=secret_key)
    handler = CallbackHandler(public_key=public_key)
    try:
        yield {"callbacks": [handler], "run_name": run_name}
    finally:
        client.flush()
        if handler.last_trace_id:
            print(f"Langfuse trace ID: {handler.last_trace_id}", file=sys.stderr)
