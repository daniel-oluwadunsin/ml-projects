"""Report, browse and review lost and found items."""

import sqlite3

import streamlit as st

from encoders import ClipEncoder, WhisperTranscriber, audio_as_wav, read_image
from store import add_report, connect, decision_for, matches, reports, review

MAX_UPLOAD = 10 * 1024 * 1024


@st.cache_resource
def clip_encoder():
    return ClipEncoder()


@st.cache_resource
def transcriber():
    return WhisperTranscriber()


def show_report(record):
    st.write(f"**{record['kind'].title()} report #{record['id']}** · {record['created_at']} UTC")
    if record["description"]:
        st.write(record["description"])
    if record["transcript"]:
        st.caption("Voice transcript")
        st.write(record["transcript"])
    if record["image"]:
        st.image(record["image"], width=260)
    if record["audio"]:
        st.audio(record["audio"])


def upload_bytes(upload):
    if upload is None:
        return None
    data = upload.getvalue()
    if len(data) > MAX_UPLOAD:
        raise ValueError("Each attachment must be 10 MB or smaller.")
    return data


def report_form(connection):
    st.subheader("Report an item")
    with st.form("report"):
        kind = st.radio("Report type", ["lost", "found"], horizontal=True)
        description = st.text_area("Description", max_chars=1500)
        image = st.file_uploader("Image", type=["jpg", "jpeg", "png", "webp"])
        audio = st.file_uploader("Audio file", type=["wav", "flac", "ogg", "mp3"])
        recording = st.audio_input("Record a description")
        submitted = st.form_submit_button("Save report", type="primary")
    if submitted:
        try:
            image_data = upload_bytes(image)
            audio_data = upload_bytes(recording if recording is not None else audio)
            if recording is not None and audio is not None:
                raise ValueError("Choose an audio file or a recording, not both.")
            if not (description.strip() or image_data or audio_data):
                raise ValueError("Add a description, image or voice recording.")
            if audio_data:
                audio_data = audio_as_wav(audio_data)
            transcript = transcriber().transcribe(audio_data) if audio_data else ""
            text = " ".join(part for part in (description.strip(), transcript) if part)
            encoder = clip_encoder()
            vectors = []
            if text:
                vectors.extend(encoder.texts([text]))
            if image_data:
                vectors.extend(encoder.images([read_image(image_data)]))
            report_id = add_report(
                connection, kind, description.strip(), transcript, image_data, audio_data, vectors
            )
            st.success(f"Report #{report_id} saved.")
            if transcript:
                st.write("Transcript:", transcript)
        except (ValueError, RuntimeError, OSError, sqlite3.Error) as error:
            st.error(str(error))


def browse(connection):
    st.subheader("Browse reports")
    kind = st.selectbox("Show", ["all", "lost", "found"])
    records = reports(connection, None if kind == "all" else kind)
    if not records:
        st.info("No reports to display.")
    for record in records:
        with st.expander(f"#{record['id']} · {record['kind'].title()} · {record['created_at']}"):
            show_report(record)


def review_matches(connection):
    st.subheader("Review potential matches")
    records = reports(connection)
    if not records:
        st.info("Create a report to start reviewing matches.")
        return
    by_id = {record["id"]: record for record in records}
    selected = st.selectbox(
        "Report", list(by_id), format_func=lambda key: f"#{key} · {by_id[key]['kind'].title()}"
    )
    show_report(by_id[selected])
    candidates = matches(connection, selected)
    if not candidates:
        st.info("There are no reports of the opposite type yet.")
    for record, similarity in candidates:
        lost_id, found_id = (
            (selected, record["id"]) if by_id[selected]["kind"] == "lost" else (record["id"], selected)
        )
        with st.expander(f"#{record['id']} · Similarity {similarity:.3f}", expanded=True):
            show_report(record)
            decision = decision_for(connection, lost_id, found_id)
            if decision:
                st.caption(f"Review: {decision}")
            confirm, dismiss = st.columns(2)
            if confirm.button("Confirm", key=f"confirm_{lost_id}_{found_id}"):
                review(connection, lost_id, found_id, "confirmed")
                st.rerun()
            if dismiss.button("Dismiss", key=f"dismiss_{lost_id}_{found_id}"):
                review(connection, lost_id, found_id, "dismissed")
                st.rerun()


def main():
    st.set_page_config(page_title="Lost and Found", layout="wide")
    st.title("Lost and Found")
    st.write("Report items and review ranked potential matches.")
    connection = connect()
    try:
        report_tab, browse_tab, match_tab = st.tabs(["Report", "Browse", "Matches"])
        with report_tab:
            report_form(connection)
        with browse_tab:
            browse(connection)
        with match_tab:
            review_matches(connection)
    finally:
        connection.close()


if __name__ == "__main__":
    main()
