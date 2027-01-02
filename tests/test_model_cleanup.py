"""Exercise provider shutdown without network requests or model weights."""

import asyncio
import unittest
from unittest.mock import Mock, patch

from inspect_ai.model import get_model

from evalsense.generation import ModelConfig
from evalsense.workflow import Pipeline, Project


class ModelCleanupTests(unittest.TestCase):
    def test_async_provider_is_closed_before_loading_the_next_model(self):
        pipeline = Pipeline([], Mock(spec=Project))
        first = get_model("mockllm/first", memoize=False)
        second = get_model("mockllm/second", memoize=False)
        events = []

        async def aclose(api):
            await asyncio.sleep(0)
            events.append(api.model_name)

        # Inspect's own close() raises when the provider overrides aclose().
        with patch.object(type(first.api), "aclose", aclose):
            pipeline._load_model(ModelConfig(first))
            pipeline._load_model(ModelConfig(second))
            self.assertEqual(events, [first.name])
            pipeline._cleanup_active_model()
            pipeline._cleanup_active_model()
            self.assertEqual(events, [first.name, second.name])

    def test_synchronous_provider_is_closed_once(self):
        pipeline = Pipeline([], Mock(spec=Project))
        model = get_model("mockllm/sync", memoize=False)
        with patch.object(model.api, "close") as close:
            pipeline._load_model(ModelConfig(model))
            pipeline._cleanup_active_model()
            pipeline._cleanup_active_model()
        close.assert_called_once_with()

    def test_async_close_error_propagates_once_inside_running_loop(self):
        pipeline = Pipeline([], Mock(spec=Project))
        model = get_model("mockllm/error", memoize=False)
        attempts = []

        async def aclose(api):
            attempts.append(api)
            await asyncio.sleep(0)
            raise RuntimeError("shutdown failed")

        async def run():
            pipeline._load_model(ModelConfig(model))
            with self.assertRaisesRegex(RuntimeError, "shutdown failed"):
                pipeline._cleanup_active_model()
            pipeline._cleanup_active_model()

        with patch.object(type(model.api), "aclose", aclose):
            asyncio.run(run())
        self.assertEqual(attempts, [model.api])
        self.assertIsNone(pipeline._active_model)
        self.assertIsNone(pipeline._active_model_config)
