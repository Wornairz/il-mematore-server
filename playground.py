"""A local page to try the meme making: ask in plain words with photos, or set every piece by hand.

    pip install -r requirements-playground.txt
    streamlit run playground.py
"""
import os
from functools import partial

import streamlit as st

import playground_ask
from mematore import server
from mematore.pictures import read_picture
from mematore.render import RenderError, blank, cutout, render

UPLOAD_TYPES = ["jpg", "jpeg", "png", "webp", "gif", "heic", "heif"]


def templates():
    return server._templates()


@st.cache_resource(show_spinner="Loading the search model…")
def index():
    """The same one the server uses when it runs in this process: the model is big."""
    return server._index()


@st.cache_data(show_spinner="Cutting out the photo…", max_entries=20)
def sticker(data, kind):
    """The picture as it will be pasted, to judge the cut on its own."""
    picture = read_picture(data)
    return cutout.cut_head(picture)[0] if kind == "face" else cutout.cut_subject(picture)


def choose_template():
    query = st.text_input("Search a meme", placeholder="e.g. the guy looking back at another girl")
    only = st.checkbox("Only memes that take a photo inside")
    if query.strip():
        found = [t for t, _ in index().search(query, len(templates()))]
    else:
        found = sorted(templates().values(), key=lambda t: t.name.lower())
    found = [t for t in found if t.pictures or not only][:30 if query.strip() else None]
    if not found:
        st.info("No memes.")
        st.stop()
    return st.selectbox("Meme", found, format_func=lambda t: t.name)


def show(result, name):
    st.image(result)
    st.download_button("Download", result, f"{name}.jpg", "image/jpeg")


def choose_model():
    """The function that asks the chosen model, or None if it is not chosen yet."""
    any_provider = "Any provider"
    way = any_provider
    if playground_ask.claude_code_available():
        way = st.radio("Model through", [any_provider, "Claude Code"], horizontal=True)
    if way != any_provider:
        model = st.text_input("Model (empty: its default)", key="claude-code-model")
        return partial(playground_ask.ask_claude_code, model=model.strip())
    preset = os.environ.get("MEMATORE_MODEL", "")
    model = st.text_input("Model", preset, key="model", placeholder="provider:model",
                          help="It must see pictures and call tools. Names are those of "
                               "[Pydantic AI](https://ai.pydantic.dev/models/overview/), such as openai:…, "
                               "google:…, anthropic:…, openrouter:…, ollama:…").strip()
    # The saved key and address belong to the provider of the saved model: never send them to another one.
    same = bool(preset) and model.split(":")[0] == preset.split(":")[0]
    saved_key, saved_url = (os.environ.get(v, "") if same else "" for v in ("MEMATORE_API_KEY", "MEMATORE_BASE_URL"))
    key = st.text_input("API key", type="password", key="key", autocomplete="off",
                        placeholder="using MEMATORE_API_KEY" if saved_key else "",
                        help="Sent only to that provider, and forgotten when you close the page.").strip()
    url = st.text_input("Base URL (optional)", saved_url, key=f"url-{same}",
                        help="For compatible services, or a model on this computer: "
                             "http://localhost:11434/v1 for Ollama.").strip()
    return partial(playground_ask.ask_provider, model=model, key=key or saved_key, base_url=url) if model else None


def ask_tab():
    """What a chat would do: the model reads the request and decides template, places and texts."""
    left, right = st.columns(2)
    with left:
        ask = choose_model()
        with st.form("ask"):
            files = st.file_uploader("Photos to use (optional)", UPLOAD_TYPES, accept_multiple_files=True)
            request = st.text_area("What do you want?", placeholder="e.g. the Sasuke meme, with him saying that he "
                                                                    "lacks seasoning")
            sent = st.form_submit_button("Make the meme")
    with right:
        if sent and not ask:
            st.error("Write which model to use first.")
        elif sent and request.strip():
            st.session_state.pop("asked", None)
            try:
                photos = [read_picture(f.getvalue(), f.name) for f in files]
                with st.spinner("The model is working on it…"):
                    st.session_state.asked = ask(request, photos)
            except (RenderError, playground_ask.AskError) as e:
                st.error(str(e))
        if "asked" in st.session_state:
            result, answer, calls = st.session_state.asked
            if result:
                show(result, "meme")
            st.write(answer)
            with st.expander("What the model called"):
                for name, arguments in calls:
                    st.write(f"`{name}`")
                    st.json(arguments)


def manual_tab():
    """Template, photos inside it and texts, with no model: to check cut-outs, fonts and positions."""
    left, right = st.columns(2)
    with left:
        t = choose_template()
        photos = []
        for i, place in enumerate(t.pictures):
            file = st.file_uploader(f"Photo for: {place.role} ({place.kind})", UPLOAD_TYPES, key=f"{t.slug}-photo-{i}")
            data = file.getvalue() if file else None
            photos.append(data)
            if data:
                try:
                    st.image(sticker(data, place.kind), caption="The cut-out", width=150)
                except RenderError as e:
                    st.error(str(e))
                    photos[-1] = None
        caption = st.text_input("Caption above (optional)", key=f"{t.slug}-caption")
        layout = st.radio("Texts", list(t.layout), horizontal=True, key=f"{t.slug}-layout") if len(t.layout) > 1 \
            else next(iter(t.layout))
        texts = [st.text_area(slot.role, key=f"{t.slug}-{layout}-{i}", height=68)
                 for i, slot in enumerate(t.slots(layout))]
    with right:
        try:
            pictures = [read_picture(d) if d else None for d in photos]
            if any(pictures) or caption.strip() or any(x.strip() for x in texts):
                result = render(t, layout, texts, pictures, caption=caption)
            else:
                result = blank(t)
            show(result, t.slug)
        except RenderError as e:
            st.error(str(e))


st.set_page_config(page_title="Il Mematore playground", layout="wide")
st.title("Il Mematore playground")
chat, manual = st.tabs(["Ask", "By hand"])
with chat:
    ask_tab()
with manual:
    manual_tab()
