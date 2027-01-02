"""Exercise Inspect's real model calls and its asynchronous provider contract."""

import asyncio
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from inspect_ai.model import Model, get_model
from inspect_ai.scorer import Score, Scorer, Target, mean, scorer
from inspect_ai.solver import TaskState, generate
from inspect_ai.util import display_type
from test_evaluation_reruns import RerunFixture

from evalsense.evaluation import Evaluator
from evalsense.generation import GenerationSteps, ModelConfig


class Judge:
    def create_scorer(self, model: Model) -> Scorer:
        @scorer(metrics=[mean()])
        def judge() -> Scorer:
            async def score(state: TaskState, target: Target) -> Score:
                answer = await model.generate(state.output.completion)
                return Score(value=int(bool(answer.completion)))

            return score

        return judge()


class ModelLoopTests(unittest.TestCase):
    def test_generation_and_judging_close_on_their_own_loops(self):
        with (
            tempfile.TemporaryDirectory() as tmp,
            patch("evalsense.workflow.project.PROJECTS_PATH", Path(tmp) / "projects"),
        ):
            fixture = RerunFixture(Path(tmp), [])
            generator = get_model("mockllm/generator", memoize=False)
            judge = get_model("mockllm/judge", memoize=False)
            experiment = fixture.experiment
            experiment.generation_steps = GenerationSteps(
                "generate", generate(), version="1"
            )
            experiment.model_config = ModelConfig(generator)
            experiment.evaluator = Evaluator(
                "judge", Judge(), model_config=ModelConfig(judge), version="1"
            )
            provider = type(generator.api)
            original = provider.generate
            calls = []
            loops = {}

            async def track(api, *args, **kwargs):
                if api is generator.api:
                    self.assertEqual(display_type(), "none")
                calls.append(("use", api.model_name))
                loops[api.model_name] = asyncio.get_running_loop()
                return await original(api, *args, **kwargs)

            async def close(api):
                await asyncio.sleep(0)
                self.assertIs(asyncio.get_running_loop(), loops[api.model_name])
                calls.append(("close", api.model_name))

            with (
                patch.object(provider, "generate", track),
                patch.object(provider, "aclose", close),
            ):
                fixture.run("json")

            self.assertEqual(
                calls,
                [
                    ("use", generator.name),
                    ("close", generator.name),
                    ("use", judge.name),
                    ("close", judge.name),
                ],
            )
            self.assertTrue(all(loop.is_closed() for loop in loops.values()))
            fixture.reopen()
            result = fixture.project.get_record(experiment.evaluation_record)
            assert result is not None
            self.assertEqual(result.status, "success")
