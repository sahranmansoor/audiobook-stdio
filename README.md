# audiobook-stdio

Turn a PDF book into an audiobook: extract the text with **PyMuPDF**, save it as a plain `.txt`, then narrate it locally with **Supertonic TTS**.

No cloud APIs are needed. The first run downloads the Supertonic model automatically.

## Features

- PDF text extraction with page-level reading order
- Light text cleanup, including rejoining words split across lines (`exam-\nple` → `example`)
- Long books split at paragraph and sentence boundaries
- 10 built-in Supertonic voices (`M1`–`M5`, `F1`–`F5`)
- Adjustable speed, quality steps, language, and characters per part
- CLI and Tkinter GUI with progress, logs, and cancellation
- Streaming WAV output, so long books do not need to fit in memory

## Requirements

- Python **3.14+**
- [uv](https://docs.astral.sh/uv/)
- Tkinter for the GUI (ships with most Python installs; on Debian/Ubuntu: `sudo apt install python3-tk`)
- An internet connection the first time the Supertonic model is downloaded

## Install

```bash
uv sync
```

Supertonic model files are cached under `~/.cache/supertonic3` on first use.

## Usage

### CLI

```bash
uv run main.py book.pdf
```

This writes:

- `book.txt` — extracted, cleaned text
- `book.wav` — synthesized audio

Override the output paths or voice:

```bash
uv run main.py book.pdf --txt notes/book.txt --wav audiobook.wav --voice F2
```

Extract text only, without synthesizing:

```bash
uv run main.py book.pdf --txt-only
```

### GUI

Launch the desktop interface explicitly:

```bash
uv run main.py --gui
```

Or simply run it with no arguments:

```bash
uv run main.py
```

The GUI lets you pick the PDF and output paths, choose a voice and language, adjust speed, quality steps, and part size, watch progress, and cancel after the current part.

## CLI options

| Option | Default | Description |
|---|---|---|
| `pdf` | required for CLI | PDF file to read; omit it to open the GUI |
| `--txt PATH` | `<pdf>.txt` | Where to write the extracted text |
| `--wav PATH` | `<pdf>.wav` | Where to write the audio |
| `--voice NAME` | `M1` | Supertonic voice (`M1`–`M5`, `F1`–`F5`) |
| `--lang CODE` | `en` | Language code passed to Supertonic |
| `--speed FLOAT` | `1.05` | Speech speed multiplier |
| `--steps INT` | `8` | Synthesis quality steps |
| `--max-chars INT` | `20000` | Maximum characters per synthesis part |
| `--txt-only` | off | Stop after writing the `.txt` |
| `--gui` | off | Launch the graphical interface |

## How it works

1. **Extract** — PyMuPDF reads every page with `page.get_text("text", sort=True)`.
2. **Clean** — whitespace is normalized, wrapped words are rejoined, and excess blank lines are collapsed.
3. **Save** — the cleaned text is written to `<pdf>.txt`.
4. **Split** — the `.txt` is read back and divided on paragraph/sentence boundaries using `--max-chars`.
5. **Narrate** — Supertonic synthesizes each part; parts are streamed into one mono 44.1 kHz, 16-bit WAV with short gaps between them.

## Notes

- **Scanned PDFs:** if a PDF has no text layer, extraction returns nothing. Run OCR first, for example with `ocrmypdf`, then rerun this tool.
- **Unsupported characters:** characters the loaded voice cannot pronounce are dropped and logged instead of aborting the job.
- **Local output files:** generated `.wav`, `.pdf`, and `.txt` files are ignored locally and are not meant to be committed.

## Project layout

- `main.py` — PDF extraction, text cleanup, Supertonic synthesis, CLI, and Tkinter GUI
- `pyproject.toml` / `uv.lock` — project metadata and locked dependencies
- `README.md` — this file
