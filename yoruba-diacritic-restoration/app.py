"""Streamlit interface for Yoruba diacritic restoration."""

import html
import unicodedata

import streamlit as st

from restoration import (
    ARTIFACTS, ContextBank, ContextEncoder, load_classical, restore_classical,
)


def split_text(text):
    """Separate words from punctuation without losing whitespace or combining marks."""
    parts = []
    for char in unicodedata.normalize("NFC", text):
        is_word = char.isalpha() or unicodedata.category(char).startswith("M")
        if parts and parts[-1][0] == is_word:
            parts[-1][1] += char
        else:
            parts.append([is_word, char])
    return parts


@st.cache_resource
def classical_model():
    return load_classical()


@st.cache_resource
def context_model():
    return ContextBank(), ContextEncoder()


def main():
    st.set_page_config(page_title="Yoruba Diacritic Restoration")
    st.title("Yoruba Diacritic Restoration")
    st.write("Restore tone marks and underdots in Yoruba text. Review the suggested changes.")
    method = st.radio("Restoration method", ["Classical", "Transformer"])
    text = st.text_area("Yoruba text", max_chars=2000)
    if st.button("Restore diacritics", type="primary", disabled=not text.strip()):
        try:
            parts = split_text(text)
            words = [part for is_word, part in parts if is_word]
            if not words:
                st.warning("Enter text containing Yoruba letters.")
                return
            if method == "Classical":
                if not (ARTIFACTS / "classical.joblib").exists():
                    st.error("Train the models first with python train.py.")
                    return
                restored = restore_classical(classical_model(), [words])[0]
            else:
                if not (ARTIFACTS / "context_bank.npz").exists():
                    st.error("Train the models first with python train.py.")
                    return
                bank, encoder = context_model()
                restored = bank.restore(encoder, [words])[0]
            iterator = iter(restored)
            result, highlighted = [], []
            for is_word, part in parts:
                if not is_word:
                    result.append(part)
                    highlighted.append(html.escape(part).replace(" ", "&nbsp;").replace("\n", "<br>"))
                else:
                    word = next(iterator)
                    result.append(word)
                    escaped = html.escape(word)
                    highlighted.append(f"<mark>{escaped}</mark>" if word != part else escaped)
            st.subheader("Restored text")
            st.code("".join(result), language=None)
            st.subheader("Corrections")
            st.markdown("".join(highlighted), unsafe_allow_html=True)
        except (OSError, ValueError) as error:
            st.error(f"Unable to restore text. Check the model files and input. {error}")


if __name__ == "__main__":
    main()
