"""Exercise transcription, embedding, storage and ranking with a supplied audio file."""

import argparse
from io import BytesIO
import json
from pathlib import Path
from tempfile import TemporaryDirectory

from encoders import ClipEncoder, WhisperTranscriber, audio_as_wav
from fixtures import image_for
from store import add_report, connect, decision_for, matches, review


def verify(audio_path):
    audio = audio_as_wav(audio_path.read_bytes())
    transcript = WhisperTranscriber().transcribe(audio)
    clip = ClipEncoder()
    bottle = image_for("bottle", "blue")
    keys = image_for("keys", "red")
    image = BytesIO()
    bottle.save(image, format="PNG")
    with TemporaryDirectory() as directory:
        connection = connect(Path(directory) / "reports.sqlite3")
        try:
            lost = add_report(connection, "lost", "A blue water bottle with a screw cap.",
                              "", image.getvalue(), None,
                              clip.texts(["A blue water bottle with a screw cap."]) + clip.images([bottle]))
            found = add_report(connection, "found", "", transcript, image.getvalue(), audio,
                               clip.texts([transcript]) + clip.images([bottle]))
            add_report(connection, "found", "A red key ring.", "", None, None,
                       clip.texts(["A red key ring."]) + clip.images([keys]))
            ranked = matches(connection, lost)
            if not ranked or ranked[0][0]["id"] != found:
                raise RuntimeError("The expected report did not rank first.")
            review(connection, lost, found, "confirmed")
            if decision_for(connection, lost, found) != "confirmed":
                raise RuntimeError("The review was not saved.")
            return {"transcript": transcript, "expected_match_rank": 1,
                    "similarity": ranked[0][1], "review_saved": True}
        finally:
            connection.close()


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--audio", type=Path, required=True)
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    result = json.dumps(verify(args.audio), indent=2) + "\n"
    if args.output:
        args.output.write_text(result)
    print(result, end="")
