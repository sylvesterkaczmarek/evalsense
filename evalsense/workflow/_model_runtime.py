"""Keep a provider's async calls and shutdown on one event loop."""

import asyncio
from collections.abc import Coroutine
from concurrent.futures import ThreadPoolExecutor
from contextvars import copy_context
from typing import Any

from inspect_ai import eval_async, score_async
from inspect_ai.log import EvalLog
from inspect_ai.model import ModelAPI
from inspect_ai.scorer import Scorer


def needs_async_close(api: ModelAPI) -> bool:
    # Inspect's default aclose() delegates to the synchronous close().
    close = getattr(api, "aclose", None)
    return callable(close) and getattr(close, "__func__", None) is not ModelAPI.aclose


class ModelRuntime:
    """An async provider can own connections tied to its first running loop."""

    def __init__(self) -> None:
        self._runner = asyncio.Runner(loop_factory=asyncio.new_event_loop)
        self._worker = None
        try:
            asyncio.get_running_loop()
        except RuntimeError:
            pass
        else:
            # A synchronous call from a notebook cannot nest another loop.
            self._worker = ThreadPoolExecutor(max_workers=1)

    def _run[T](self, call: Coroutine[Any, Any, T]) -> T:
        if self._worker is None:
            return self._runner.run(call, context=copy_context())
        return self._worker.submit(
            self._runner.run, call, context=copy_context()
        ).result()

    def evaluate(self, **options: Any) -> list[EvalLog]:
        # Inspect accepts display and trace only at its synchronous entry point.
        # Use its own display setup, including conversation concurrency limits.
        if "display" in options or "trace" in options:
            from inspect_ai._eval.eval import init_eval_display

            options["max_tasks"], options["max_samples"] = init_eval_display(
                options.pop("display", None),
                options.pop("trace", None),
                options.get("max_tasks"),
                options.get("max_samples"),
                options.get("model"),
            )
        return self._run(eval_async(**options))

    def score(self, *, scorers: Scorer, **options: Any) -> EvalLog:
        # The minimum supported Inspect version requires a list here.
        return self._run(score_async(scorers=[scorers], **options))

    def close(self, api: ModelAPI) -> None:
        try:
            self._run(api.aclose())
        finally:
            if self._worker is None:
                self._runner.close()
            else:
                with self._worker:
                    self._worker.submit(self._runner.close).result()
