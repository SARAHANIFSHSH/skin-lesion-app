"""Hosted demo.  streamlit run streamlit_app.py"""
import numpy as np
import streamlit as st
from PIL import Image

from src.inference import Analyser

st.set_page_config(page_title="Skin Lesion Screening - Research Prototype")
st.title("Skin Lesion Screening - Research Prototype")
st.warning("For study and demonstration only. This is not a diagnosis. "
           "Do not upload photos that identify a person.")
st.caption("Trained on dermatoscope images of 7 lesion types (HAM10000, CC BY-NC 4.0). "
           "In testing, the top prediction found only 45% of melanomas.")


@st.cache_resource
def load_analyser():
    return Analyser()


file = st.file_uploader("Skin lesion image", type=["jpg", "jpeg", "png"])
if file:
    image = np.array(Image.open(file).convert("RGB"))
    st.image(image, caption="Uploaded image", width=350)
    with st.spinner("Analysing..."):
        probs, heatmap, note = load_analyser()(image)
    if probs:
        st.subheader("Top 3 matches")
        for name, value in sorted(probs.items(), key=lambda x: -x[1])[:3]:
            st.progress(min(value, 1.0), text=f"{name}: {value:.0%}")
        st.image(heatmap, caption="Where the model looked", width=350)
        st.text(note)
        if "SUSPICIOUS" in note:
            st.error("Next step: book a dermatologist soon.")
        elif "NOT SURE" in note:
            st.info("Next step: show it to a doctor, because the model could not decide.")
        else:
            st.info("Next step: watch it, and see a doctor if it changes, bleeds or itches.")
        st.caption("Treatment and medicine must be decided by a doctor.")
    else:
        st.error(note)
