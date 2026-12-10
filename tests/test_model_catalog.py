from Code.core import dbb_inference
from Code.scripts import compare_models


EXPECTED = ["llama3.2-vision:11b","llama3.2:3b","llama3.1:8b","mistral:7b-instruct-v0.3-q4_K_M","qwen2.5:7b-instruct"]


def test_catalog_and_cli_defaults():
    assert list(dbb_inference.MODELS) == EXPECTED
    assert compare_models.MODELS == EXPECTED


def test_available_models_are_filtered_and_ordered(monkeypatch):
    class Response:
        def raise_for_status(self):
            pass

        def json(self):
            return {'models': [{'name': name} for name in [EXPECTED[-1], 'unrelated:latest', EXPECTED[0]]]}

    monkeypatch.setattr(dbb_inference.requests, 'get', lambda *args, **kwargs: Response())
    assert dbb_inference.models_available() == [EXPECTED[0], EXPECTED[-1]]
