"""ContextGuard evaluation workspace."""

import streamlit as st

st.set_page_config(
    page_title="ContextGuard",
    page_icon="🛡️",
    layout="wide",
    initial_sidebar_state="expanded",
)

pages = [
    st.Page("pages/overview.py", title="Workspace", icon=":material/home:", default=True),
    st.Page("pages/experiments.py", title="New evaluation", icon=":material/play_circle:"),
    st.Page("pages/results.py", title="Results", icon=":material/monitoring:"),
]

st.title("ContextGuard")
st.caption("Context evaluation workspace")
navigation = st.navigation(pages)
navigation.run()
