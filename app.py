"""Streamlit interface for the Naive Bayes phishing message detector."""
import streamlit as st

from inference import classify, load_model

st.set_page_config(page_title="Phishing Message Detector", page_icon="🛡️")
st.title("Phishing Message Detector")
st.caption("Naive Bayes screening aid. The result is a model estimate, "
           "not a replacement for your own judgment.")

try:
    load_model()
except FileNotFoundError as err:
    st.error(str(err))
    st.stop()

if "msg" not in st.session_state:
    st.session_state.msg = ""

msg = st.text_area("Paste a message to check", key="msg", height=180)
col1, col2 = st.columns(2)
analyze = col1.button("Analyze")
col2.button("Clear", on_click=lambda: st.session_state.update(msg=""))

if analyze:
    result = classify(msg)
    if result is None:
        st.warning("Please enter a message that contains words to analyze.")
    else:
        label, conf = result
        if label == "Phishing":
            st.error(f"Phishing - confidence {conf:.1%}")
        else:
            st.success(f"Legitimate - confidence {conf:.1%}")
        st.caption("The confidence is a relative indicator, not a guarantee. "
                   "Verify suspicious messages through the sender's official channel "
                   "and avoid clicking links, even when the result is Legitimate.")
        st.caption("Your message is processed in memory and is not stored.")
