# Il Mematore

Server MCP per cercare meme in linguaggio naturale e crearli, anche con le proprie immagini. Le interfacce (Claude, ChatGPT, un bot) stanno fuori e si collegano al server: capire la richiesta e scegliere tra i candidati spetta a loro. Qui non c'è nessun LLM e non serve nessuna chiave API.

| Parte | Cosa fa |
|---|---|
| `mematore/catalog.py` | legge i template dalla repo [meme-dataset](https://github.com/Wornairz/meme-dataset) |
| `mematore/rag/` | la ricerca: embedding multilingue e indice in memoria |
| `mematore/render/` | scrive i testi, ritaglia e inserisce le foto, affianca le immagini |
| `mematore/pictures.py` | legge le immagini dell'utente: file, indirizzo web o data URI |
| `mematore/server.py` | il server MCP, uno strato sottile sopra le altre parti |

`rag` e `render` non si conoscono tra loro e non sanno nulla di MCP: lo controlla `tests/test_separation.py`.

## Installazione

Servono git, Python (3.10 o più recente: provato con la 3.13) e circa 3 GB liberi. Le due repo vanno clonate una accanto all'altra.

```bash
git clone https://github.com/Wornairz/meme-dataset.git
git clone https://github.com/Wornairz/Il-Mematore.git
cd Il-Mematore
python3 -m venv .venv
source .venv/bin/activate            # su Windows: .venv\Scripts\activate
pip install -r requirements.txt
python -m mematore.rag "il tizio che suda davanti a due pulsanti"
```

L'ultimo comando prova la ricerca: il primo risultato deve essere `two-buttons`. Va eseguito prima di passare a Claude Desktop, perché la prima volta scarica il modello (2,2 GB) e costruisce l'indice, e ci mette qualche minuto.

### Collegarlo a Claude Desktop

In Claude Desktop apri Impostazioni > Sviluppatore > Modifica configurazione, che porta al file `claude_desktop_config.json`. Aggiungi `il-mematore` dentro `mcpServers`, lasciando gli altri server che ci sono già. Al posto di `/percorso` metti la cartella che contiene le due repo:

```json
{
  "mcpServers": {
    "il-mematore": {
      "command": "/percorso/Il-Mematore/.venv/bin/python",
      "args": ["-m", "mematore.server"],
      "env": { "PYTHONPATH": "/percorso/Il-Mematore" }
    }
  }
}
```

Su Windows il comando è `C:\\percorso\\Il-Mematore\\.venv\\Scripts\\python.exe`, con le barre doppie anche in `PYTHONPATH`.

Chiudi del tutto Claude Desktop, riaprilo e chiedi per esempio "cercami il meme del tizio che suda davanti a due pulsanti".

### Aggiornarlo

`git pull` in tutte e due le cartelle, `pip install -r requirements.txt` se sono cambiate le dipendenze, poi riavvia Claude Desktop.

### Altri client

```bash
python -m mematore.server          # su stdio: lo avvia il client
python -m mematore.server --http   # su http://127.0.0.1:8000/mcp
```

Se `meme-dataset` sta altrove, indicala con la variabile `MEME_DATASET_DIR`.

Il server HTTP non ha autenticazione: per ora va usato solo in locale.

## Le tue immagini

Si possono usare in due modi, anche insieme:

- **Dentro il meme**, per i template che lo prevedono (campo `pictures` del dataset): al posto del volto di un personaggio, o in un punto libero come quello che l'omino di "C'mon do something" tocca col bastone. Lo sfondo viene tolto da solo; per i volti resta solo la testa. È un ritaglio incollato, non un face swap realistico.
- **Affiancate** a un meme o tra loro, in riga o in colonna, con una didascalia sopra.

In Claude Desktop le foto allegate alla chat non arrivano agli strumenti: indica il percorso del file, il suo nome se sta in Download, Scrivania o Immagini (oppure nella cartella `MEME_PHOTOS_DIR`), o un link. Per esempio: "metti la faccia di marco.jpg su Drake, no alla palestra, sì al divano".

Funzionano meglio foto con un solo volto, non di profilo. Se ce ne sono più di uno viene preso il più grande.

Ritaglio e volto usano due modelli locali (ISNet, 170 MB, e YuNet), scaricati in `.cache/` al primo avvio: le foto non escono dal computer.

## Strumenti

- `search_memes(query, n, with_pictures)`: i template più vicini per significato, con descrizione, uso, testi richiesti, posti per le immagini e indirizzo dell'immagine.
- `get_template(slug)`: i dettagli di un template e la sua immagine.
- `render_meme(slug, layout, texts, images)`: scrive i testi, inserisce le eventuali immagini e restituisce il meme. Se un testo non ci sta, l'errore dice quanto può essere lungo. Dei template GIF usa solo il primo fotogramma. Nelle app che supportano le [MCP Apps](https://modelcontextprotocol.io/extensions/apps/overview), come Claude Desktop, il meme compare direttamente in chat con il pulsante per scaricarlo (`mematore/viewer.html`).
- `make_collage(panels, caption, direction)`: affianca fino a 4 riquadri (meme o immagini) con una didascalia facoltativa. Con `--http` le immagini si passano solo come link o data URI, non come percorsi.

## Frasi in italiano

Il dataset è in inglese, le richieste no. `mematore/rag/phrases_it.txt` aggiunge a ogni meme qualche frase in italiano: chi o cosa si vede e quando si usa. Un meme aggiunto al dataset si trova anche senza, ma conviene scriverne la riga; `eval.rag.run` elenca quelli che mancano.

## Test

```bash
pytest                         # veloci, senza modello
python -m eval.rag.run -v      # quanto spesso la ricerca trova il meme giusto
```

L'indice si ricostruisce da solo quando cambiano i testi. Indice e modello stanno in `.cache/`.
