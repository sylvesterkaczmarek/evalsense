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
        # Only the sync wrapper accepts display and trace. Set the display
        # first so eval_async applies its own conversation concurrency limits.
        display = options.pop("display", None)
        if options.pop("trace", False):
            display = "conversation"
        if not options.get("run_samples", True):
            display = "none"
        if display is not None:
            # Inspect exposes a public display getter but no setter for eval_async.
            # Keep this dependency local to callers requesting a display mode.
            from inspect_ai.util._display import init_display_type  # pyright: ignore[reportPrivateImportUsage]

            init_display_type(display)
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
