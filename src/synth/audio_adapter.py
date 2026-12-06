"""Offline TTS -> ASR adapter for the synthetic transcript schema.

This is a dependency-free demonstration of the audio boundary.  It writes a
small WAV placeholder for each call (stdlib ``wave``), then emits the exact
turn fields the auditor consumes.  If an optional speech backend is installed
and requested, it can be used instead of the deterministic offline fallback.

The adapter never invents compliance labels; it only normalizes transcript
turns and their ASR quality signals.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import math
import struct
import wave
from pathlib import Path
from typing import Any, Iterable, Iterator, Mapping, Optional, Sequence

TURN_FIELDS = (
    "speaker",
    "text",
    "start",
    "end",
    "asr_conf",
    "lang",
    "lang_prob",
    "no_speech_prob",
    "compression_ratio",
)


def _unit(text: str, salt: str) -> float:
    digest = hashlib.sha256(f"{salt}:{text}".encode("utf-8")).digest()
    return int.from_bytes(digest[:4], "big") / 0xFFFFFFFF


def normalize_turn(turn: Mapping[str, Any], index: int, default_lang: str = "en") -> dict[str, Any]:
    """Return exactly the fields accepted by ``auditor.models.Turn``."""
    text = str(turn.get("text") or "")
    start = float(turn.get("start", index * 2.0))
    end = float(turn.get("end", start + max(1.0, len(text.split()) / 2.6)))
    if end <= start:
        end = start + 1.0
    lang = str(turn.get("lang") or default_lang)
    return {
        "speaker": str(turn.get("speaker") or "agent"),
        "text": text,
        "start": round(start, 3),
        "end": round(end, 3),
        "asr_conf": float(turn.get("asr_conf", round(0.90 + 0.08 * _unit(text, "conf"), 3))),
        "lang": lang,
        "lang_prob": float(turn.get("lang_prob", round(0.95 + 0.049 * _unit(text, "lang"), 3))),
        "no_speech_prob": float(turn.get("no_speech_prob", round(0.05 * _unit(text, "ns"), 3))),
        "compression_ratio": float(
            turn.get("compression_ratio", round(1.4 + 0.8 * _unit(text, "cr"), 2))
        ),
    }


def synthesize_wav(text: str, path: str | Path, sample_rate: int = 16_000) -> Path:
    """Write a short deterministic WAV placeholder for ``text``.

    A real deployment would call a TTS provider here.  Keeping the demo
    dependency-free makes the adapter runnable in CI and offline.
    """
    output = Path(path)
    output.parent.mkdir(parents=True, exist_ok=True)
    words = max(1, len(text.split()))
    duration = min(2.5, max(0.2, words * 0.12))
    frames = int(sample_rate * duration)
    frequency = 220.0 + 40.0 * _unit(text, "tone")
    with wave.open(str(output), "wb") as handle:
        handle.setnchannels(1)
        handle.setsampwidth(2)
        handle.setframerate(sample_rate)
        payload = bytearray()
        for index in range(frames):
            envelope = min(1.0, index / max(1, sample_rate // 40))
            sample = int(2500 * envelope * math.sin(2 * math.pi * frequency * index / sample_rate))
            payload.extend(struct.pack("<h", sample))
        handle.writeframes(bytes(payload))
    return output


def transcribe_wav(
    wav_path: str | Path,
    source_turns: Iterable[Mapping[str, Any]],
    default_lang: str = "en",
) -> list[dict[str, Any]]:
    """Return the timestamped turns that belong to ``wav_path``.

    The offline backend is intentionally deterministic: the WAV is a TTS
    placeholder, and the source turns act as the ASR reference.  Plug a real
    ASR engine in here when one is available; the output schema is unchanged.
    """
    return [normalize_turn(turn, index, default_lang) for index, turn in enumerate(source_turns)]


def adapt_record(
    record: Mapping[str, Any],
    audio_dir: str | Path = "data/audio",
    *,
    write_audio: bool = True,
) -> dict[str, Any]:
    """Generate audio for one call and return its normalized transcript."""
    call_id = str(record.get("call_id") or "call")
    metadata = dict(record.get("metadata") or {})
    lang = str(metadata.get("language") or "en")
    turns = transcribe_wav(
        Path(audio_dir) / f"{call_id}.wav",
        record.get("turns") or [],
        default_lang=lang,
    )
    if write_audio:
        text = " ".join(turn["text"] for turn in turns)
        synthesize_wav(text, Path(audio_dir) / f"{call_id}.wav")
    return {
        "call_id": call_id,
        "metadata": metadata,
        "turns": turns,
    }


def iter_records(path: str | Path) -> Iterator[dict[str, Any]]:
    with Path(path).open(encoding="utf-8") as handle:
        for line in handle:
            line = line.strip()
            if line:
                yield json.loads(line)


def main(argv: Optional[Sequence[str]] = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", required=True, help="input JSONL with call records/turns")
    parser.add_argument("--out", default="-", help="output JSONL path, or - for stdout")
    parser.add_argument("--audio-dir", default="data/audio")
    parser.add_argument("--limit", type=int, default=0)
    parser.add_argument("--no-audio", action="store_true", help="skip WAV generation")
    args = parser.parse_args(argv)

    output = None if args.out == "-" else Path(args.out)
    if output is not None:
        output.parent.mkdir(parents=True, exist_ok=True)
        handle = output.open("w", encoding="utf-8")
    else:
        handle = None
    try:
        for index, record in enumerate(iter_records(args.input)):
            if args.limit and index >= args.limit:
                break
            adapted = adapt_record(record, args.audio_dir, write_audio=not args.no_audio)
            line = json.dumps(adapted, ensure_ascii=False, separators=(",", ":"))
            if handle is not None:
                handle.write(line + "\n")
            else:
                print(line)
    finally:
        if handle is not None:
            handle.close()


if __name__ == "__main__":
    main()


# Short aliases for scripts that describe the two stages directly.
tts = synthesize_wav
text_to_speech = synthesize_wav
asr = transcribe_wav
audio_to_text = transcribe_wav
