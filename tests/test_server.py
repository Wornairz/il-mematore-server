import asyncio
import io
import json

import pytest
from mcp import Client
from PIL import Image

from conftest import WordEmbedder
from mematore import server
from mematore.rag import Index
from mematore.render import cutout


@pytest.fixture
def call(templates, monkeypatch):
    index = Index(templates, embedder=WordEmbedder())
    monkeypatch.setattr(server, "_templates", lambda: {t.slug: t for t in templates})
    monkeypatch.setattr(server, "_index", lambda: index)

    def run(tool, **args):
        async def go():
            async with Client(server.mcp) as c:
                return await c.call_tool(tool, args)
        return asyncio.run(go())
    return run


def test_search(call):
    r = call("search_memes", query="tutto brucia", english="everything burns", language="it", n=1)
    [found] = r.structured_content["result"]
    assert found["slug"] == "dog"
    assert found["layouts"] == {"boxes": ["the sign", "the tag"]}
    assert found["image_url"].endswith("/images/dog.png")


def test_get_template_gives_the_details_and_the_picture(call):
    details, image = call("get_template", slug="cat").content
    assert [t["role"] for t in json.loads(details.text)["layouts"]["ttbt"]] == ["top: the setup", "bottom: the punchline"]
    assert image.mime_type == "image/jpeg"


def test_render(call):
    r = call("render_meme", slug="cat", layout="ttbt", texts=["one", "two"])
    assert not r.is_error and [c.type for c in r.content] == ["image"]


def test_the_client_can_read_what_went_wrong(call):
    r = call("render_meme", slug="cat", layout="ttbt", texts=["one"])
    assert r.is_error and "takes 2 texts, got 1" in r.content[0].text
    r = call("get_template", slug="nope")
    assert r.is_error and "no template 'nope'" in r.content[0].text


def test_the_finished_meme_comes_with_a_view_that_shows_it_in_the_chat():
    async def go():
        async with Client(server.mcp) as c:
            tools = {t.name: t for t in (await c.list_tools()).tools}
            uri = tools["render_meme"].meta["ui"]["resourceUri"]
            return (await c.read_resource(uri)).contents[0]
    page = asyncio.run(go())
    assert page.mime_type == "text/html;profile=mcp-app"
    assert "ui/notifications/tool-result" in page.text


def test_search_can_keep_only_templates_that_take_a_picture(call):
    [found] = call("search_memes", query="when you cry", english="when you cry", language="en", with_pictures=True).structured_content["result"]
    assert found["slug"] == "dog" and found["pictures"] == ["the dog", "the bone"]


def test_the_users_pictures_go_in_the_meme_and_next_to_it(call, tmp_path, monkeypatch):
    monkeypatch.setattr(cutout, "cut_head", lambda im: (im, None))
    photo = tmp_path / "friend.png"
    Image.new("RGB", (200, 200), "red").save(photo)
    monkeypatch.setenv("MEME_PHOTOS_DIR", str(tmp_path))
    r = call("render_meme", slug="dog", layout="boxes", texts=["", ""], images=["friend.png"])
    assert not r.is_error and [c.type for c in r.content] == ["image"]
    r = call("render_meme", slug="cat", extra_picture=str(photo), position="below", caption="above")
    assert not r.is_error and [c.type for c in r.content] == ["image"]


def test_over_http_the_caller_cannot_name_files_of_the_server(call, tmp_path, monkeypatch):
    monkeypatch.setattr(server, "_local_files", False)
    r = call("render_meme", slug="cat", extra_picture="/etc/passwd")
    assert r.is_error and "not as file paths" in r.content[0].text


def test_the_app_is_told_which_argument_takes_the_files_of_the_chat():
    async def go():
        async with Client(server.mcp) as c:
            return {t.name: t for t in (await c.list_tools()).tools}
    tool = asyncio.run(go())["render_meme"]
    assert tool.meta["openai/fileParams"] == ["attachments"]
    assert tool.meta["ui"]["resourceUri"]
    schema = tool.input_schema["$defs"]["Attachment"]
    assert schema["required"] == ["download_url", "file_id"] and schema["additionalProperties"] is False


def test_attached_files_are_downloaded_and_never_read_from_disk(call, monkeypatch):
    seen = []
    monkeypatch.setattr(server, "load_picture",
                        lambda source, local_files=True: seen.append((source, local_files)) or Image.new("RGBA", (9, 9)))
    monkeypatch.setattr(cutout, "cut_head", lambda im: (im, None))
    attached = [{"download_url": "https://files.example/a", "file_id": "file_1"}]
    r = call("render_meme", slug="dog", layout="boxes", texts=["", ""], attachments=attached)
    assert not r.is_error and seen == [("https://files.example/a", False)]
    r = call("render_meme", slug="cat", extra_picture="attachment:2", attachments=attached)
    assert r.is_error and "1 files were attached" in r.content[0].text


def test_a_photo_uploaded_through_a_one_time_link_can_be_used(call, monkeypatch):
    from starlette.testclient import TestClient

    monkeypatch.setenv("PUBLIC_URL", "https://meme.example/")
    [link] = server.new_upload_link()
    assert link["upload_url"].startswith("https://meme.example/upload/")
    path = link["upload_url"].removeprefix("https://meme.example")
    photo = io.BytesIO()
    Image.new("RGB", (50, 50), "red").save(photo, "PNG")
    with TestClient(server.mcp.streamable_http_app()) as http:
        assert http.put(path, content=photo.getvalue()).status_code == 200
        assert http.put(path, content=b"again").status_code == 404
        assert http.put("/upload/made-up", content=b"x").status_code == 404
    r = call("render_meme", slug="cat", extra_picture=link["picture"])
    assert not r.is_error
    r = call("render_meme", slug="cat", extra_picture="upload:made-up")
    assert r.is_error and "ask for a new link" in r.content[0].text
