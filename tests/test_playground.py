"""The "Ask" tab with a scripted model in place of a real one. Skipped without requirements-playground.txt."""
import asyncio
import json

import pytest
from PIL import Image

pytest.importorskip("pydantic_ai")
from pydantic_ai.messages import ModelResponse, TextPart, ToolCallPart, UserPromptPart
from pydantic_ai.models.function import FunctionModel

import playground_ask
from conftest import WordEmbedder
from mematore import server
from mematore.rag import Index


@pytest.fixture(autouse=True)
def small_server(templates, monkeypatch):
    index = Index(templates, embedder=WordEmbedder())
    monkeypatch.setattr(server, "_templates", lambda: {t.slug: t for t in templates})
    monkeypatch.setattr(server, "_index", lambda: index)


def test_the_model_sees_the_photo_and_the_meme_comes_back(tmp_path):
    def script(messages, info):
        turn = sum(isinstance(m, ModelResponse) for m in messages)
        if turn == 0:
            [prompt] = [p for p in messages[0].parts if isinstance(p, UserPromptPart)]
            assert prompt.content[0].media_type == "image/jpeg" and "photo 1: " in prompt.content[1]
            assert {t.name for t in info.function_tools} >= {"search_memes", "render_meme"}
            assert "Il Mematore finds meme templates" in info.instructions
            return ModelResponse(parts=[ToolCallPart("search_memes", {"query": "when you cry", "english": "when you cry", "language": "en"})])
        if turn == 1:
            path = messages[0].parts[-1].content[1].split("photo 1: ")[1].rstrip(")")
            return ModelResponse(parts=[ToolCallPart("render_meme", json.dumps({"slug": "cat", "extra_picture": path}))])
        return ModelResponse(parts=[TextPart("Here it is.")])

    text, seen = playground_ask._attach("the cat with this", [Image.new("RGBA", (50, 50), "red")], tmp_path)
    meme, answer, calls = asyncio.run(playground_ask._run(FunctionModel(script), text, seen))
    assert meme.startswith(b"\xff\xd8") and answer == "Here it is."
    assert [name for name, _ in calls] == ["search_memes", "render_meme"] and calls[1][1]["slug"] == "cat"


def test_the_model_can_correct_a_wrong_call():
    def script(messages, info):
        turn = sum(isinstance(m, ModelResponse) for m in messages)
        if turn < 2:
            return ModelResponse(parts=[ToolCallPart("render_meme", {"slug": "cat", "layout": "ttbt",
                                                                     "texts": ["one"] * (turn + 1)})])
        return ModelResponse(parts=[TextPart("Done.")])

    meme, _, calls = asyncio.run(playground_ask._run(FunctionModel(script), "a cat", []))
    assert meme and len(calls) == 2


@pytest.mark.parametrize("model, key, message", [
    ("just-a-name", "k", "provider:model"),
    ("nobody:some-model", "k", "nobody"),
    ("openai:some-model", "", "needs an API key"),
])
def test_a_wrong_model_explains_why(model, key, message, monkeypatch):
    for name in ("OPENAI_API_KEY", "OPENAI_BASE_URL"):
        monkeypatch.delenv(name, raising=False)
    with pytest.raises(playground_ask.AskError, match=message):
        playground_ask.ask_provider("a cat", model=model, key=key)
