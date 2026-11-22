"""Turn a PDF book into an audiobook.

Pipeline: PDF -> text (PyMuPDF) -> .txt -> speech (Supertonic) -> .wav.
"""

from __future__ import annotations

import argparse
import re
from pathlib import Path

import numpy as np
import pymupdf
import soundfile as sf
from supertonic import TTS

DEFAULT_VOICE = "M1"
DEFAULT_LANG = "en"
DEFAULT_SPEED = 1.05
DEFAULT_STEPS = 8
DEFAULT_MAX_CHARS = 20_000
PART_GAP_SECONDS = 0.5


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


def _drop_unsupported(text: str, tts: TTS) -> str:
    """Remove characters the loaded model cannot pronounce."""
    valid, unsupported = tts.model.text_processor.validate_text(text)
    if valid:
        return text

    for char in unsupported:
        text = text.replace(char, " ")
    preview = " ".join(repr(char) for char in unsupported[:10])
    print(f"  dropped {len(unsupported)} unsupported character(s): {preview}")
    return re.sub(r"[ \t]+", " ", text)


def synthesize(
    parts: list[str],
    wav_path: Path,
    *,
    voice: str,
    lang: str,
    speed: float,
    steps: int,
) -> None:
    tts = TTS(auto_download=True)
    style = tts.get_voice_style(voice_name=voice)
    gap = np.zeros(int(PART_GAP_SECONDS * tts.sample_rate), dtype=np.float32)

    wav_path.parent.mkdir(parents=True, exist_ok=True)
    with sf.SoundFile(
        wav_path, mode="w", samplerate=tts.sample_rate, channels=1, subtype="PCM_16"
    ) as output:
        for index, part in enumerate(parts, start=1):
            print(
                f"[{index}/{len(parts)}] synthesizing {len(part):,} characters...",
                flush=True,
            )
            part = _drop_unsupported(part, tts)
            wav, duration = tts.synthesize(
                part,
                voice_style=style,
                lang=lang,
                speed=speed,
                total_steps=steps,
            )
            output.write(wav.squeeze())
            if index < len(parts):
                output.write(gap)
            print(f"          {float(np.asarray(duration).ravel()[0]):.1f}s of audio")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Extract text from a PDF with PyMuPDF and narrate it with Supertonic."
    )
    parser.add_argument("pdf", type=Path, help="PDF to read")
    parser.add_argument("--txt", type=Path, help="where to write the text (default: <pdf>.txt)")
    parser.add_argument("--wav", type=Path, help="where to write the audio (default: <pdf>.wav)")
    parser.add_argument("--voice", default=DEFAULT_VOICE, help="Supertonic voice (default: M1)")
    parser.add_argument("--lang", default=DEFAULT_LANG, help="language code (default: en)")
    parser.add_argument("--speed", type=float, default=DEFAULT_SPEED, help="speech speed")
    parser.add_argument("--steps", type=int, default=DEFAULT_STEPS, help="synthesis quality steps")
    parser.add_argument(
        "--max-chars",
        type=int,
        default=DEFAULT_MAX_CHARS,
        help="characters per synthesis part (default: 20000)",
    )
    parser.add_argument("--txt-only", action="store_true", help="stop after writing the .txt")
    return parser.parse_args()


def main() -> None:
    args = parse_args()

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

    parts = split_into_parts(txt_path.read_text(encoding="utf-8"), args.max_chars)
    print(f"Synthesizing {len(parts)} part(s) with voice {args.voice} ({args.lang})...")
    synthesize(
        parts,
        wav_path,
        voice=args.voice,
        lang=args.lang,
        speed=args.speed,
        steps=args.steps,
    )
    print(f"Saved audio to {wav_path}")


if __name__ == "__main__":
    main()
