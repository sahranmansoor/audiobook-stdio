"""Turn a PDF book into an audiobook.

Pipeline: PDF -> text (PyMuPDF) -> .txt -> speech (Supertonic) -> .wav.

Usage:
    python audiobook.py book.pdf          # CLI (unchanged)
    python audiobook.py                   # GUI (no arguments)
    python audiobook.py --gui             # GUI explicitly
"""

from __future__ import annotations

import argparse
import queue
import re
import threading
import time
from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pymupdf
import soundfile as sf
from supertonic import TTS

try:  # Tk ships with most Pythons; Debian/Ubuntu need `apt install python3-tk`.
    import tkinter as tk
    from tkinter import filedialog, messagebox, ttk
except ImportError:  # keep the CLI usable on headless boxes
    tk = None

DEFAULT_VOICE = "M1"
DEFAULT_LANG = "en"
DEFAULT_SPEED = 1.05
DEFAULT_STEPS = 8
DEFAULT_MAX_CHARS = 20_000
PART_GAP_SECONDS = 0.5

# Editable in the GUI; adjust if your Supertonic build ships other voices.
VOICES = ["M1", "M2", "M3", "M4", "M5", "F1", "F2", "F3", "F4", "F5"]

LogFn = Callable[[str], None]


# --------------------------------------------------------------------------- #
# Pipeline
# --------------------------------------------------------------------------- #


def extract_text(pdf_path: Path) -> str:
    """Extract the text layer of every page and lightly clean it."""
    with pymupdf.open(pdf_path) as document:
        pages = [page.get_text("text", sort=True) for page in document]
    return clean_text("\n\n".join(pages))


def clean_text(raw: str) -> str:
    """Normalize whitespace and rejoin words split across lines."""
    text = raw.replace("\r\n", "\n").replace("\r", "\n").replace("\x0c", "\n")

    lines = [re.sub(r"[ \t]+", " ", line).strip() for line in text.split("\n")]
    text = "\n".join(lines)

    # Rejoin words split across lines ("exam-\nple" -> "example"); a following
    # lowercase letter means it's a wrapped word, not a real dash.
    text = re.sub(
        r"(\w)-\n(.)",
        lambda match: (
            match.group(1) + match.group(2)
            if match.group(2).islower()
            else match.group(0)
        ),
        text,
    )
    return re.sub(r"\n{3,}", "\n\n", text).strip()


def split_into_parts(text: str, max_chars: int) -> list[str]:
    """Split text on paragraph (and, if needed, sentence) boundaries."""
    parts: list[str] = []
    current = ""

    for paragraph in re.split(r"\n\s*\n+", text.strip()):
        paragraph = paragraph.strip()
        if not paragraph:
            continue

        for piece in _split_paragraph(paragraph, max_chars):
            if not current:
                current = piece
            elif len(current) + 2 + len(piece) <= max_chars:
                current += "\n\n" + piece
            else:
                parts.append(current)
                current = piece

    if current:
        parts.append(current)
    return parts


def _split_paragraph(paragraph: str, max_chars: int) -> list[str]:
    if len(paragraph) <= max_chars:
        return [paragraph]

    pieces: list[str] = []
    current = ""

    for sentence in re.split(r"(?<=[.!?])\s+", paragraph):
        while len(sentence) > max_chars:
            if current:
                pieces.append(current)
                current = ""
            pieces.append(sentence[:max_chars])
            sentence = sentence[max_chars:].lstrip()

        if not sentence:
            continue
        if current and len(current) + 1 + len(sentence) > max_chars:
            pieces.append(current)
            current = sentence
        else:
            current = f"{current} {sentence}".strip()

    if current:
        pieces.append(current)
    return pieces


def _drop_unsupported(text: str, tts: TTS, log: LogFn) -> str:
    """Remove characters the loaded model cannot pronounce."""
    valid, unsupported = tts.model.text_processor.validate_text(text)
    if valid:
        return text

    for char in unsupported:
        text = text.replace(char, " ")
    preview = " ".join(repr(char) for char in unsupported[:10])
    log(f"  dropped {len(unsupported)} unsupported character(s): {preview}")
    return re.sub(r"[ \t]+", " ", text)


def synthesize(
    parts: list[str],
    wav_path: Path,
    *,
    voice: str,
    lang: str,
    speed: float,
    steps: int,
    log: LogFn = print,
    on_progress: Callable[[int, int], None] | None = None,
    cancel: threading.Event | None = None,
) -> bool:
    """Write all parts to one WAV. Returns False if cancelled mid-way."""
    log("Loading Supertonic model (first run downloads it)...")
    tts = TTS(auto_download=True)
    style = tts.get_voice_style(voice_name=voice)
    gap = np.zeros(int(PART_GAP_SECONDS * tts.sample_rate), dtype=np.float32)
    total = len(parts)

    wav_path.parent.mkdir(parents=True, exist_ok=True)
    with sf.SoundFile(
        wav_path, mode="w", samplerate=tts.sample_rate, channels=1, subtype="PCM_16"
    ) as output:
        for index, part in enumerate(parts, start=1):
            if cancel is not None and cancel.is_set():
                return False

            log(f"[{index}/{total}] synthesizing {len(part):,} characters...")
            part = _drop_unsupported(part, tts, log)
            if not part.strip():
                log("          nothing pronounceable left, skipped")
            else:
                wav, duration = tts.synthesize(
                    part,
                    voice_style=style,
                    lang=lang,
                    speed=speed,
                    total_steps=steps,
                )
                output.write(wav.squeeze())
                if index < total:
                    output.write(gap)
                log(f"          {float(np.asarray(duration).ravel()[0]):.1f}s of audio")

            if on_progress is not None:
                on_progress(index, total)
    return True


# --------------------------------------------------------------------------- #
# GUI
# --------------------------------------------------------------------------- #


@dataclass(frozen=True)
class Job:
    """Everything the worker thread needs, snapshotted on the main thread."""

    pdf: Path
    txt: Path
    wav: Path
    voice: str
    lang: str
    speed: float
    steps: int
    max_chars: int
    txt_only: bool


class AudiobookGUI:
    def __init__(self, root: tk.Tk) -> None:
        self.root = root
        root.title("PDF → Audiobook")
        root.geometry("780x660")
        root.minsize(700, 560)

        self.pdf = tk.StringVar()
        self.txt = tk.StringVar()
        self.wav = tk.StringVar()
        self.voice = tk.StringVar(value=DEFAULT_VOICE)
        self.lang = tk.StringVar(value=DEFAULT_LANG)
        self.speed = tk.DoubleVar(value=DEFAULT_SPEED)
        self.steps = tk.IntVar(value=DEFAULT_STEPS)
        self.max_chars = tk.IntVar(value=DEFAULT_MAX_CHARS)
        self.status = tk.StringVar(value="Pick a PDF to begin.")
        self.progress = tk.DoubleVar(value=0.0)

        self.messages: queue.Queue[tuple[str, object]] = queue.Queue()
        self.cancel = threading.Event()
        self.worker: threading.Thread | None = None
        self._running = False
        self._started = 0.0
        self._phase = ""
        self._txt_touched = False
        self._wav_touched = False
        self._inputs: list[ttk.Widget] = []

        self._build()
        self._poll()
        root.protocol("WM_DELETE_WINDOW", self._on_close)

    # -- layout ------------------------------------------------------------ #

    def _build(self) -> None:
        self.root.columnconfigure(0, weight=1)
        self.root.rowconfigure(0, weight=1)

        main = ttk.Frame(self.root, padding=12)
        main.grid(sticky="nsew")
        main.columnconfigure(1, weight=1)
        main.rowconfigure(6, weight=1)

        self._path_row(main, 0, "PDF file:", self.pdf, self._browse_pdf)

        out = ttk.LabelFrame(main, text="Output", padding=8)
        out.grid(row=1, column=0, columnspan=3, sticky="ew", pady=(8, 0))
        out.columnconfigure(1, weight=1)
        self._path_row(
            out,
            0,
            "Text (.txt):",
            self.txt,
            lambda: self._browse_output(self.txt, ".txt", "Save text as"),
        )
        self._path_row(
            out,
            1,
            "Audio (.wav):",
            self.wav,
            lambda: self._browse_output(self.wav, ".wav", "Save audio as"),
        )

        settings = ttk.LabelFrame(main, text="Voice & synthesis", padding=8)
        settings.grid(row=2, column=0, columnspan=3, sticky="ew", pady=(8, 0))
        settings.columnconfigure(1, weight=1)
        settings.columnconfigure(3, weight=1)

        voice = self._setting(
            settings,
            0,
            0,
            "Voice:",
            ttk.Combobox,
            textvariable=self.voice,
            values=VOICES,
            width=10,
        )
        self._setting(
            settings, 0, 2, "Language:", ttk.Entry, textvariable=self.lang, width=10
        )
        self._setting(
            settings,
            1,
            0,
            "Speed:",
            ttk.Spinbox,
            textvariable=self.speed,
            from_=0.5,
            to=2.0,
            increment=0.05,
            format="%.2f",
            width=10,
        )
        self._setting(
            settings,
            1,
            2,
            "Quality steps:",
            ttk.Spinbox,
            textvariable=self.steps,
            from_=1,
            to=64,
            increment=1,
            width=10,
        )
        self._setting(
            settings,
            2,
            0,
            "Max chars/part:",
            ttk.Spinbox,
            textvariable=self.max_chars,
            from_=500,
            to=200_000,
            increment=1000,
            width=10,
        )
        voice.configure(state="normal")  # editable: unknown names still allowed
        ttk.Label(settings, text="smaller parts = more pauses", foreground="#666").grid(
            row=2, column=2, columnspan=2, sticky="w", padx=6
        )

        buttons = ttk.Frame(main)
        buttons.grid(row=3, column=0, columnspan=3, sticky="ew", pady=(12, 0))
        self.extract_button = ttk.Button(
            buttons, text="Extract text only", command=lambda: self._start(True)
        )
        self.extract_button.pack(side="left")
        self.audio_button = ttk.Button(
            buttons, text="Create audiobook", command=lambda: self._start(False)
        )
        self.audio_button.pack(side="left", padx=(8, 0))
        self.cancel_button = ttk.Button(
            buttons, text="Cancel", command=self._cancel, state="disabled"
        )
        self.cancel_button.pack(side="left", padx=(8, 0))
        ttk.Label(
            buttons, text="Cancel stops after the current part.", foreground="#666"
        ).pack(side="left", padx=(12, 0))

        ttk.Progressbar(main, variable=self.progress, maximum=100).grid(
            row=4, column=0, columnspan=3, sticky="ew", pady=(12, 4)
        )
        ttk.Label(main, textvariable=self.status, wraplength=700, justify="left").grid(
            row=5, column=0, columnspan=3, sticky="w"
        )

        log_frame = ttk.Frame(main)
        log_frame.grid(row=6, column=0, columnspan=3, sticky="nsew", pady=(8, 0))
        log_frame.columnconfigure(0, weight=1)
        log_frame.rowconfigure(0, weight=1)
        self.log = tk.Text(
            log_frame,
            height=12,
            wrap="word",
            font="TkFixedFont",
            state="disabled",
            borderwidth=1,
            relief="solid",
        )
        self.log.grid(row=0, column=0, sticky="nsew")
        bar = ttk.Scrollbar(log_frame, orient="vertical", command=self.log.yview)
        bar.grid(row=0, column=1, sticky="ns")
        self.log.configure(yscrollcommand=bar.set)
        self.log.tag_configure("error", foreground="#b00020")
        self.log.tag_configure("ok", foreground="#0a7d28")

    def _path_row(self, parent, row, label, var, command) -> None:
        ttk.Label(parent, text=label).grid(
            row=row, column=0, sticky="w", padx=6, pady=4
        )
        entry = ttk.Entry(parent, textvariable=var)
        entry.grid(row=row, column=1, sticky="ew", padx=6, pady=4)
        button = ttk.Button(parent, text="Browse…", command=command)
        button.grid(row=row, column=2, padx=6, pady=4)
        self._inputs.extend([entry, button])
        if var is self.pdf:
            entry.bind("<FocusOut>", lambda _e: self._sync_outputs())
        else:
            entry.bind("<Key>", lambda _e: self._mark_touched(var))

    def _setting(self, parent, row, col, label, factory, **kwargs):
        ttk.Label(parent, text=label).grid(
            row=row, column=col, sticky="w", padx=6, pady=4
        )
        widget = factory(parent, **kwargs)
        widget.grid(row=row, column=col + 1, sticky="w", padx=6, pady=4)
        self._inputs.append(widget)
        return widget

    # -- file dialogs ------------------------------------------------------ #

    def _browse_pdf(self) -> None:
        path = filedialog.askopenfilename(
            title="Choose a PDF",
            filetypes=[("PDF files", "*.pdf"), ("All files", "*.*")],
        )
        if path:
            self.pdf.set(path)
            self._sync_outputs()

    def _browse_output(self, var: tk.StringVar, ext: str, title: str) -> None:
        current = var.get().strip() or self.pdf.get().strip() or f"book{ext}"
        initial = Path(current).expanduser()
        path = filedialog.asksaveasfilename(
            title=title,
            defaultextension=ext,
            initialdir=str(initial.parent),
            initialfile=initial.with_suffix(ext).name,
            filetypes=[(f"{ext[1:].upper()} files", f"*{ext}"), ("All files", "*.*")],
        )
        if path:
            var.set(path)
            self._mark_touched(var)

    def _mark_touched(self, var: tk.StringVar) -> None:
        if var is self.txt:
            self._txt_touched = True
        elif var is self.wav:
            self._wav_touched = True

    def _sync_outputs(self) -> None:
        """Derive output paths from the PDF unless the user overrode them."""
        pdf = self.pdf.get().strip()
        if not pdf:
            return
        base = Path(pdf).expanduser()
        if not self._txt_touched:
            self.txt.set(str(base.with_suffix(".txt")))
        if not self._wav_touched:
            self.wav.set(str(base.with_suffix(".wav")))

    # -- running ----------------------------------------------------------- #

    def _start(self, txt_only: bool) -> None:
        if self._running:
            return

        pdf_path = Path(self.pdf.get().strip()).expanduser()
        if not pdf_path.is_file():
            messagebox.showerror("PDF not found", f"Not a file:\n{pdf_path}")
            return
        try:
            speed = float(self.speed.get())
            steps = int(self.steps.get())
            max_chars = int(self.max_chars.get())
        except (tk.TclError, ValueError):
            messagebox.showerror(
                "Invalid settings", "Speed, steps and max chars must be numbers."
            )
            return
        if max_chars < 100 or steps < 1 or speed <= 0:
            messagebox.showerror(
                "Invalid settings", "Use max chars ≥ 100, steps ≥ 1 and speed > 0."
            )
            return

        self._sync_outputs()
        job = Job(
            pdf=pdf_path,
            txt=Path(self.txt.get().strip()).expanduser(),
            wav=Path(self.wav.get().strip()).expanduser(),
            voice=self.voice.get().strip() or DEFAULT_VOICE,
            lang=self.lang.get().strip() or DEFAULT_LANG,
            speed=speed,
            steps=steps,
            max_chars=max_chars,
            txt_only=txt_only,
        )

        self.cancel.clear()
        self._clear_log()
        self.progress.set(0)
        self._phase = "Extracting text"
        self._started = time.monotonic()
        self._set_running(True)
        self.worker = threading.Thread(target=self._run, args=(job,), daemon=True)
        self.worker.start()

    def _run(self, job: Job) -> None:
        """Worker thread: talks to the UI only through the queue."""
        post = self.messages.put
        log: LogFn = lambda message: post(("log", message))
        try:
            log(f"Extracting text from {job.pdf}...")
            text = extract_text(job.pdf)
            if not text:
                raise RuntimeError(
                    "No text found in this PDF. It may be scanned; "
                    "run OCR (e.g. ocrmypdf) first."
                )
            job.txt.parent.mkdir(parents=True, exist_ok=True)
            job.txt.write_text(text + "\n", encoding="utf-8")
            log(f"Wrote {len(text):,} characters to {job.txt}")

            if job.txt_only:
                post(("done", f"Text saved to {job.txt}"))
                return

            # Read the .txt back so Supertonic gets exactly the file on disk.
            parts = split_into_parts(job.txt.read_text(encoding="utf-8"), job.max_chars)
            if not parts:
                raise RuntimeError("Nothing left to synthesize after splitting.")
            log(
                f"Synthesizing {len(parts)} part(s) with voice {job.voice} ({job.lang})..."
            )
            post(("phase", f"Part 0/{len(parts)}"))

            finished = synthesize(
                parts,
                job.wav,
                voice=job.voice,
                lang=job.lang,
                speed=job.speed,
                steps=job.steps,
                log=log,
                on_progress=lambda done, total: post(("progress", (done, total))),
                cancel=self.cancel,
            )
            if finished:
                post(("done", f"Audio saved to {job.wav}"))
            else:
                post(("cancelled", f"Cancelled — partial audio kept at {job.wav}"))
        except Exception as exc:  # surfaced in the log, never swallowed
            post(("error", f"{type(exc).__name__}: {exc}"))

    def _cancel(self) -> None:
        self.cancel.set()
        self.cancel_button.configure(state="disabled")
        self._append_log("Cancelling after the current part...")

    def _set_running(self, running: bool) -> None:
        self._running = running
        state = "disabled" if running else "normal"
        for widget in self._inputs:
            widget.configure(state=state)
        for button in (self.extract_button, self.audio_button):
            button.configure(state=state)
        self.cancel_button.configure(state="normal" if running else "disabled")

    # -- UI pump ----------------------------------------------------------- #

    def _poll(self) -> None:
        try:
            while True:
                kind, payload = self.messages.get_nowait()
                if kind == "log":
                    self._append_log(str(payload))
                elif kind == "phase":
                    self._phase = str(payload)
                elif kind == "progress":
                    done, total = payload
                    self.progress.set(100 * done / max(total, 1))
                    self._phase = f"Part {done}/{total}"
                elif kind == "done":
                    self._finish(str(payload))
                    self.progress.set(100)
                elif kind == "cancelled":
                    self._finish(str(payload))
                elif kind == "error":
                    self._finish(str(payload), error=True)
        except queue.Empty:
            pass

        if self._running:
            self.status.set(
                f"{self._phase}  ·  {_fmt_elapsed(time.monotonic() - self._started)}"
            )
        self.root.after(80, self._poll)

    def _finish(self, message: str, *, error: bool = False) -> None:
        self._set_running(False)
        self._append_log(message, "error" if error else "ok")
        self.status.set(message)
        if error:
            self.root.bell()

    def _append_log(self, message: str, tag: str | None = None) -> None:
        self.log.configure(state="normal")
        self.log.insert("end", message + "\n", tag or ())
        self.log.see("end")
        self.log.configure(state="disabled")

    def _clear_log(self) -> None:
        self.log.configure(state="normal")
        self.log.delete("1.0", "end")
        self.log.configure(state="disabled")

    def _on_close(self) -> None:
        if self._running and not messagebox.askyesno(
            "Quit?", "Synthesis is running. Cancel and quit?"
        ):
            return
        self.cancel.set()
        self.root.destroy()


def _fmt_elapsed(seconds: float) -> str:
    minutes, secs = divmod(int(seconds), 60)
    hours, minutes = divmod(minutes, 60)
    return f"{hours}:{minutes:02d}:{secs:02d}" if hours else f"{minutes}:{secs:02d}"


def run_gui() -> None:
    if tk is None:
        raise SystemExit(
            "Tkinter is not available. Install it (e.g. apt install python3-tk)."
        )
    root = tk.Tk()
    AudiobookGUI(root)
    root.mainloop()


# --------------------------------------------------------------------------- #
# CLI
# --------------------------------------------------------------------------- #


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Extract text from a PDF with PyMuPDF and narrate it with Supertonic."
    )
    parser.add_argument(
        "pdf", type=Path, nargs="?", help="PDF to read (omit for the GUI)"
    )
    parser.add_argument(
        "--gui", action="store_true", help="launch the graphical interface"
    )
    parser.add_argument(
        "--txt", type=Path, help="where to write the text (default: <pdf>.txt)"
    )
    parser.add_argument(
        "--wav", type=Path, help="where to write the audio (default: <pdf>.wav)"
    )
    parser.add_argument(
        "--voice", default=DEFAULT_VOICE, help="Supertonic voice (default: M1)"
    )
    parser.add_argument(
        "--lang", default=DEFAULT_LANG, help="language code (default: en)"
    )
    parser.add_argument(
        "--speed", type=float, default=DEFAULT_SPEED, help="speech speed"
    )
    parser.add_argument(
        "--steps", type=int, default=DEFAULT_STEPS, help="synthesis quality steps"
    )
    parser.add_argument(
        "--max-chars",
        type=int,
        default=DEFAULT_MAX_CHARS,
        help="characters per synthesis part (default: 20000)",
    )
    parser.add_argument(
        "--txt-only", action="store_true", help="stop after writing the .txt"
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    if args.gui or args.pdf is None:
        run_gui()
        return

    pdf_path = args.pdf.expanduser()
    if not pdf_path.is_file():
        raise SystemExit(f"PDF not found: {pdf_path}")

    txt_path = (args.txt or pdf_path.with_suffix(".txt")).expanduser()
    wav_path = (args.wav or pdf_path.with_suffix(".wav")).expanduser()

    print(f"Extracting text from {pdf_path}...")
    text = extract_text(pdf_path)
    if not text:
        raise SystemExit(
            "No text found in this PDF. It may be scanned; run OCR (e.g. ocrmypdf) first."
        )

    txt_path.parent.mkdir(parents=True, exist_ok=True)
    txt_path.write_text(text + "\n", encoding="utf-8")
    print(f"Wrote {len(text):,} characters to {txt_path}")

    if args.txt_only:
        return

    # Read the .txt back so the text fed to Supertonic is exactly the file on disk.
    parts = split_into_parts(txt_path.read_text(encoding="utf-8"), args.max_chars)
    print(f"Synthesizing {len(parts)} part(s) with voice {args.voice} ({args.lang})...")
    finished = synthesize(
        parts,
        wav_path,
        voice=args.voice,
        lang=args.lang,
        speed=args.speed,
        steps=args.steps,
    )
    print(f"Saved audio to {wav_path}" if finished else f"Partial audio at {wav_path}")


if __name__ == "__main__":
    main()
