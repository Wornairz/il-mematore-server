# Il Mematore

An MCP server to find memes in natural language and make them, with your own pictures too. It works with any MCP client and any model: the interfaces (a chat app, a bot) live elsewhere and connect to the server, and understanding the request and choosing among the candidates is up to them. There is no LLM in the server and it needs no API key.

| Part | What it does |
|---|---|
| `mematore/catalog.py` | reads the templates from the [meme-dataset](https://github.com/Wornairz/meme-dataset) repository |
| `mematore/rag/` | the search: multilingual embeddings and an in-memory index |
| `mematore/render/` | writes the texts, cuts out the photos and puts them in |
| `mematore/pictures.py` | reads the user's pictures: file, web address or data URI |
| `mematore/server.py` | the MCP server, a thin layer over the other parts |

`rag` and `render` do not know each other and know nothing about MCP: `tests/test_separation.py` checks it.

## Installation

You need git, Python (3.10 or later: tried with 3.13) and about 3 GB of free space. Clone the two repositories next to each other.

```bash
git clone https://github.com/Wornairz/meme-dataset.git
git clone https://github.com/Wornairz/il-mematore-server.git
cd il-mematore-server
python3 -m venv .venv
source .venv/bin/activate            # on Windows: .venv\Scripts\activate
pip install -r requirements.txt
python -m mematore.rag "the guy sweating in front of two buttons"
```

The last command tries the search: the first result must be `two-buttons`. Run it before connecting an app, because the first time it downloads the model (1.2 GB) and builds the index, which takes a few minutes.

### Connecting it to an app

Any app that can start a local MCP server will do. Most take this configuration, where `/path` is the folder that holds the two repositories:

```json
{
  "mcpServers": {
    "il-mematore": {
      "command": "/path/il-mematore-server/.venv/bin/python",
      "args": ["-m", "mematore.server"],
      "env": { "PYTHONPATH": "/path/il-mematore-server" }
    }
  }
}
```

On Windows the command is `C:\\path\\il-mematore-server\\.venv\\Scripts\\python.exe`, with double backslashes in `PYTHONPATH` too.

Where it goes depends on the app: look for "MCP servers" in its settings or documentation. In Claude Desktop, for example, it is Settings > Developer > Edit Config. If there are other servers, add `il-mematore` next to them. Then quit the app completely, open it again and ask, for example, "find me the meme of the guy sweating in front of two buttons".

### Updating it

`git pull` in both folders, `pip install -r requirements.txt` if the dependencies changed, then restart the app.

### Starting it by hand

```bash
python -m mematore.server          # on stdio: the client starts it
python -m mematore.server --http   # on http://127.0.0.1:8000/mcp
```

If `meme-dataset` is somewhere else, set `MEME_DATASET_DIR`.

The HTTP server has no authentication and no rate limits: whoever knows the address can use it. To put it online it needs at least the limits.

## Texts and fonts

- **On the picture**: Impact, white, in capitals, with a black outline and a soft shadow. Top and bottom texts (`ttbt`) are as big as they can be without covering too much, get smaller rather than cover a face, and have similar sizes.
- **On blank space**, such as Drake's empty panels, a sign or a speech bubble, and in the caption above the meme: Arial, black, as typed.
- **In boxes**, texts are tilted as the box says (`angle` in the dataset), and the longer a text is the smaller it is, even when there is room for more.

Impact and Arial cannot be redistributed, so they are used if the computer has them, as macOS and Windows do. Otherwise two free lookalikes in `mematore/render/fonts/` take their place: Anton and Liberation Sans. On Linux, install the Microsoft core fonts to get the real ones.

## Your own pictures

The model decides from the request where a photo goes:

- **In the meme**, for the templates that allow it (`pictures` in the dataset): in place of a character's face, or in an empty spot such as the one the stick figure of "C'mon do something" pokes. The background is removed automatically; for faces only the head is kept. It is a cut and paste, not a realistic face swap.
- **Next to the meme**, on any template, as the one who talks to Sasuke or reacts to what the template shows (`extra_picture`): on the right, on the left, above or below, as the scene needs (`position`).

A photo can be given as a file path, as a file name if it is in Downloads, Desktop or Pictures (or in the `MEME_PHOTOS_DIR` folder), or as a link. For example: "put the face in marco.jpg on Drake, no to the gym, yes to the couch".

### Photos attached to the chat

The model sees the attached photo but cannot copy its content into a tool call: the app has to. It takes the server online over HTTPS, and one of these:

- **The app passes the files by itself**, in the `attachments` argument (`openai/fileParams`, as ChatGPT does).
- **The model has a code sandbox with network access** to the server's domain, as Claude can: when `PUBLIC_URL` is set there is the `new_upload_link` tool, and the model uploads the photo from there.

```bash
PUBLIC_URL=https://meme.example.com python -m mematore.server --http
```

Uploaded photos stay in memory for 30 minutes and are never written to disk. With the local server (stdio) attachments do not arrive: use the file name.

Photos with a single face, not in profile, work best. If there are several, the biggest is used.

Cut-outs and faces use two local models (ISNet, 170 MB, and YuNet), downloaded to `.cache/` at the first start: the photos never leave the computer.

## Tools

- `search_memes(query, english, language, n, with_pictures)`: the closest templates by meaning, with description, usage, texts they take, places for pictures and image address.
- `get_template(slug)`: the details of a template and its image.
- `render_meme(slug, layout, texts, images, extra_picture, position, caption)`: makes the meme and returns it. If a text does not fit, the error says how long it can be. Only the first frame of GIF templates is used. In apps that support [MCP Apps](https://modelcontextprotocol.io/extensions/apps/overview) the meme shows up right in the chat with a button to download it (`mematore/viewer.html`).

With `--http`, pictures can only be links, data URIs or uploads, not paths.

## Searching in any language

The dataset is in English, requests are not. `search_memes` takes each request twice: in the user's own words (`query`) and in English (`english`), translated by the model that calls it. The English finds most memes; the original words find names and catchphrases that a translation loses, such as a meme that only exists in Italian. There is nothing to write for a new meme or a new language.

Some memes only work in one language, and the dataset says which with their `language` field. `search_memes` also takes the user's `language` and leaves out the memes of the others, unless the request names them.

The search model is [EmbeddingGemma](https://huggingface.co/google/embeddinggemma-300m), which runs on your computer and is released under the [Gemma terms](https://ai.google.dev/gemma/terms).

## Playground

After the [installation](#installation), search test included:

```bash
pip install -r requirements-playground.txt
streamlit run playground.py
```

It opens at http://127.0.0.1:8501, reachable only from your computer.

- **Ask**: attach the photos and write what you want, as in a chat. A model understands the request, using this MCP server and nothing else, and it sees the photos you attach. You choose how to reach it:
  - **Any provider**: write the model as `provider:model`, with the names of [Pydantic AI](https://ai.pydantic.dev/models/overview/), and your API key, which the page forgets when you close it. The model must see pictures and call tools. For a compatible service, or a model on your computer, add its base URL.
  - **Claude Code**, if it is installed, with the account it is signed in to and no key.
- **By hand**: you choose template, photos inside it, caption and texts, to check cut-outs, fonts and positions without a model.

To avoid filling in the "Ask" tab every time, set `LLM_MODEL` and `LLM_API_KEY` before starting the page: see [Environment variables](#environment-variables).

The page installs the packages for OpenAI, Google and Anthropic, which cover the services compatible with them. For another provider, install its own, for example `pip install "pydantic-ai-slim[mistral]"`.

## Environment variables

All optional.

| Variable | Used by | What it is |
|---|---|---|
| `LLM_MODEL` | playground | the model that understands the requests, as `provider:model`: `openai:gpt-6-luna`, `anthropic:claude-haiku-5-5`, `google:…`, `ollama:…` |
| `LLM_API_KEY` | playground | the key of that provider |
| `LLM_BASE_URL` | playground | the address of a compatible service or of a local model, for example `http://localhost:11434/v1` for Ollama |
| `MEME_DATASET_DIR` | server, playground | the folder of `meme-dataset`, if it is not next to this one |
| `MEME_PHOTOS_DIR` | server, playground | the folder where photos given by name are searched, in place of Downloads, Desktop and Pictures |
| `MEME_IMAGES_URL` | server | the web address of the template images, given in the search results |
| `EMBEDDING_MODEL` | server, playground | the search model: `gemma` (default), `e5-large`, bigger, or `mpnet`, `minilm` or `potion`, smaller and less accurate |
| `PUBLIC_URL` | server with `--http` | the address where the server is reachable from the internet |

## Tests

```bash
pytest                         # fast, no model
python -m eval.rag.run -v      # how often the search finds the right meme
```

The index is rebuilt automatically when the texts change. Index and models are in `.cache/`.
