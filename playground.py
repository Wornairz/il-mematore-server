"""A local page to try the meme making by hand: pick a template, upload photos, write the texts. No LLM.

    pip install -r requirements-playground.txt
    streamlit run playground.py
"""
import os

import streamlit as st

from mematore.catalog import load_templates
from mematore.pictures import read_picture
from mematore.rag import DEFAULT_MODEL, Index
from mematore.render import RenderError, blank, compose, cutout, meme, render

UPLOAD_TYPES = ["jpg", "jpeg", "png", "webp", "gif", "heic", "heif"]


@st.cache_resource
def templates():
    return {t.slug: t for t in load_templates()}


@st.cache_resource(show_spinner="Carico il modello di ricerca…")
def index():
    return Index(list(templates().values()), os.environ.get("MEMATORE_EMBEDDINGS", DEFAULT_MODEL))


@st.cache_data(show_spinner="Ritaglio la foto…", max_entries=20)
def sticker(data, kind):
    """The picture as it will be pasted, to judge the cut on its own."""
    picture = read_picture(data)
    return cutout.cut_head(picture)[0] if kind == "face" else cutout.cut_subject(picture)


def choose_template():
    query = st.text_input("Cerca un meme", placeholder="es. il tizio che si gira a guardare un'altra")
    only = st.checkbox("Solo i meme in cui si può mettere una foto", value=True)
    if query.strip():
        found = [t for t, _ in index().search(query, len(templates()))]
    else:
        found = sorted(templates().values(), key=lambda t: t.name.lower())
    found = [t for t in found if t.pictures or not only][:30 if query.strip() else None]
    if not found:
        st.info("Nessun meme.")
        st.stop()
    return st.selectbox("Meme", found, format_func=lambda t: t.name)


def meme_tab():
    left, right = st.columns(2)
    with left:
        t = choose_template()
        photos = []
        for i, place in enumerate(t.pictures):
            what = "volto" if place.kind == "face" else "oggetto"
            file = st.file_uploader(f"Foto per: {place.role} ({what})", UPLOAD_TYPES, key=f"{t.slug}-photo-{i}")
            data = file.getvalue() if file else None
            photos.append(data)
            if data:
                try:
                    st.image(sticker(data, place.kind), caption="Il ritaglio", width=150)
                except RenderError as e:
                    st.error(str(e))
                    photos[-1] = None
        layout = st.radio("Testi", list(t.layout), horizontal=True, key=f"{t.slug}-layout") if len(t.layout) > 1 \
            else next(iter(t.layout))
        texts = [st.text_area(slot.role, key=f"{t.slug}-{layout}-{i}", height=68)
                 for i, slot in enumerate(t.slots(layout))]
    with right:
        try:
            pictures = [read_picture(d) if d else None for d in photos]
            if any(pictures) or any(x.strip() for x in texts):
                result = render(t, layout, texts, pictures)
                st.session_state.last_meme = t, layout, texts, pictures
            else:
                result = blank(t)
            st.image(result)
            st.download_button("Scarica", result, f"{t.slug}.jpg", "image/jpeg")
        except RenderError as e:
            st.error(str(e))


def collage_tab():
    left, right = st.columns(2)
    with left:
        last = st.session_state.get("last_meme")
        with_meme = last and st.checkbox(f"Metti per primo il meme dell'altra scheda ({last[0].name})")
        files = st.file_uploader("Immagini da affiancare, nell'ordine", UPLOAD_TYPES, accept_multiple_files=True)
        caption = st.text_input("Didascalia sopra (facoltativa)")
        direction = st.radio("Disposizione", ["row", "column"], horizontal=True,
                             format_func={"row": "affiancate", "column": "una sotto l'altra"}.get)
    with right:
        try:
            panels = [meme(*last)] if with_meme else []
            panels += [read_picture(f.getvalue(), f.name) for f in files]
            if not panels:
                st.info("Carica almeno un'immagine.")
                return
            if len(panels) > 4:
                st.warning("Al massimo 4 riquadri: uso i primi 4.")
            result = compose(panels[:4], caption, direction)
            st.image(result)
            st.download_button("Scarica", result, "collage.jpg", "image/jpeg")
        except RenderError as e:
            st.error(str(e))


st.set_page_config(page_title="Il Mematore, prove", layout="wide")
st.title("Il Mematore, banco di prova")
one, many = st.tabs(["Meme", "Affianca immagini"])
with one:
    meme_tab()
with many:
    collage_tab()
