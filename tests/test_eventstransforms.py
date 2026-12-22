# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the license found in the
# LICENSE file in the root directory of this source tree.

from pathlib import Path

import numpy as np
import pandas as pd
import soundfile as sf
from neuralset.events.transforms import ChunkEvents
from neuralset.events.utils import standardize_events

from tribev2.demo_utils import get_audio_and_text_events
from tribev2.eventstransforms import ExtractWordsFromAudio


def _write_silent_wav_with_tsv(
    tmp_path: Path,
    duration_s: float,
    words: list[dict],
    stem: str = "clip",
    sr: int = 16000,
) -> Path:
    wav_path = tmp_path / f"{stem}.wav"
    sf.write(wav_path, np.zeros(int(sr * duration_s), dtype=np.float32), sr)
    tsv_path = tmp_path / f"{stem}.tsv"
    pd.DataFrame(words).to_csv(tsv_path, sep="\t", index=False)
    return wav_path


def test_extract_words_from_chunked_audio_and_offsets(tmp_path: Path) -> None:
    wav_path = _write_silent_wav_with_tsv(
        tmp_path,
        duration_s=150.0,
        words=[
            {"text": "first", "start": 10.0, "duration": 0.4, "sequence_id": 0},
            {"text": "edge", "start": 59.8, "duration": 0.5, "sequence_id": 0},
            {"text": "boundary", "start": 60.0, "duration": 0.4, "sequence_id": 1},
            {"text": "late", "start": 130.0, "duration": 0.5, "sequence_id": 2},
        ],
    )
    events = standardize_events(
        pd.DataFrame(
            [
                {
                    "type": "Audio",
                    "filepath": str(wav_path),
                    "start": 5.0,
                    "timeline": "t1",
                    "subject": "s1",
                }
            ]
        )
    )
    chunked = ChunkEvents(
        event_type_to_chunk="Audio", max_duration=60, min_duration=30
    )(events)
    assert len(chunked[chunked["type"] == "Audio"]) == 3

    out = ExtractWordsFromAudio()(chunked)
    words = out[out["type"] == "Word"].sort_values("start").reset_index(drop=True)
    assert words["text"].tolist() == ["first", "edge", "boundary", "late"]
    assert np.allclose(words["start"].to_numpy(), [15.0, 64.8, 65.0, 135.0])
    assert np.allclose(words["stop"].to_numpy(), [15.4, 65.3, 65.4, 135.5])


def test_extract_words_sliced_audio_offset_and_empty_chunks(tmp_path: Path) -> None:
    wav_path = _write_silent_wav_with_tsv(
        tmp_path,
        duration_s=150.0,
        words=[
            {"text": "before", "start": 10.0, "duration": 0.5, "sequence_id": 0},
            {"text": "inside", "start": 70.0, "duration": 0.5, "sequence_id": 1},
            {"text": "after", "start": 130.0, "duration": 0.5, "sequence_id": 2},
        ],
    )
    events = standardize_events(
        pd.DataFrame(
            [
                {
                    "type": "Audio",
                    "filepath": str(wav_path),
                    "start": 20.0,
                    "offset": 60.0,
                    "duration": 30.0,
                    "frequency": 16000,
                    "timeline": "t1",
                    "subject": "s1",
                },
                {
                    "type": "Audio",
                    "filepath": str(wav_path),
                    "start": 50.0,
                    "offset": 90.0,
                    "duration": 30.0,
                    "frequency": 16000,
                    "timeline": "t1",
                    "subject": "s1",
                },
            ]
        )
    )
    out = ExtractWordsFromAudio()(events)
    words = out[out["type"] == "Word"]
    assert words["text"].tolist() == ["inside"]
    assert np.allclose(words["start"].to_numpy(), [30.0])


def test_extract_words_empty_transcript(tmp_path: Path) -> None:
    wav_path = tmp_path / "empty.wav"
    sf.write(wav_path, np.zeros(16000, dtype=np.float32), 16000)
    (tmp_path / "empty.tsv").write_text("", encoding="utf-8")
    events = standardize_events(
        pd.DataFrame(
            [
                {
                    "type": "Audio",
                    "filepath": str(wav_path),
                    "start": 0.0,
                    "timeline": "t1",
                    "subject": "s1",
                }
            ]
        )
    )
    out = ExtractWordsFromAudio()(events)
    assert (out["type"] == "Word").sum() == 0


def test_get_audio_and_text_events_long_clip_no_duplication(tmp_path: Path) -> None:
    wav_path = _write_silent_wav_with_tsv(
        tmp_path,
        duration_s=150.0,
        words=[
            {
                "text": "Alpha",
                "start": 10.0,
                "duration": 0.5,
                "sequence_id": 0,
                "sentence": "Alpha one.",
            },
            {
                "text": "one.",
                "start": 10.6,
                "duration": 0.5,
                "sequence_id": 0,
                "sentence": "Alpha one.",
            },
            {
                "text": "Bravo",
                "start": 70.0,
                "duration": 0.5,
                "sequence_id": 1,
                "sentence": "Bravo two.",
            },
            {
                "text": "two.",
                "start": 70.6,
                "duration": 0.5,
                "sequence_id": 1,
                "sentence": "Bravo two.",
            },
            {
                "text": "Charlie",
                "start": 130.0,
                "duration": 0.5,
                "sequence_id": 2,
                "sentence": "Charlie three.",
            },
            {
                "text": "three.",
                "start": 130.6,
                "duration": 0.5,
                "sequence_id": 2,
                "sentence": "Charlie three.",
            },
        ],
    )
    events = pd.DataFrame(
        [
            {
                "type": "Audio",
                "filepath": str(wav_path),
                "start": 0.0,
                "timeline": "default",
                "subject": "default",
            }
        ]
    )
    out = get_audio_and_text_events(events)
    audio_rows = out[out["type"] == "Audio"]
    word_rows = out[out["type"] == "Word"].sort_values("start").reset_index(drop=True)
    text_rows = out[out["type"] == "Text"]

    assert len(audio_rows) == 3
    assert word_rows["text"].tolist() == [
        "Alpha",
        "one.",
        "Bravo",
        "two.",
        "Charlie",
        "three.",
    ]
    assert np.allclose(
        word_rows["start"].to_numpy(), [10.0, 10.6, 70.0, 70.6, 130.0, 130.6]
    )
    assert word_rows["stop"].max() <= 150.0
    assert len(text_rows) == 1
    assert text_rows.iloc[0]["text"] == "Alpha one. Bravo two. Charlie three"
