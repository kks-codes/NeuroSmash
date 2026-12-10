import os

import pandas as pd
import requests
import streamlit as st

API_URL = os.environ.get("API_URL", "http://localhost:8000")
HIDE_CLIPS = {"clip1"} 

st.set_page_config(page_title="NeuroSmash", layout="wide")


@st.cache_data(ttl=300, show_spinner=False)
def api_get(path):
    """Returns (json, error). 404 is returned as an error string, not a crash."""
    try:
        r = requests.get(f"{API_URL}{path}", timeout=90)
        if r.status_code == 200:
            return r.json(), None
        return None, f"{r.status_code}: {r.text[:150]}"
    except requests.RequestException as e:
        return None, str(e)


@st.cache_data(ttl=300, show_spinner=False)
def api_image(name):
    try:
        r = requests.get(f"{API_URL}/images/{name}", timeout=90)
        return r.content if r.status_code == 200 else None
    except requests.RequestException:
        return None


st.title("NeuroSmash")
st.caption("Badminton movement analysis from single-camera video: pose, hit detection, "
           "joint angles, and flags relative to the player's own baseline.")

with st.spinner("Connecting to the API (it can take up to a minute if the server was asleep)..."):
    clips, err = api_get("/clips")

if err:
    st.error(f"Can't reach the API at {API_URL}. Is uvicorn running? ({err})")
    st.stop()

clips = [c for c in clips if c not in HIDE_CLIPS]
clip = st.sidebar.selectbox("Clip", clips)
st.sidebar.markdown(
    "**How to read this**\n\n"
    "Flags compare each hit to the player's *own* other hits. "
    "They show inconsistency, not good or bad technique. "
    "There are no injury thresholds."
)

tab_hits, tab_flags, tab_angles, tab_contacts, tab_images = st.tabs(
    ["Hits", "Flags", "Angles", "Ball contacts", "Frames"]
)

with tab_hits:
    data, err = api_get(f"/clips/{clip}/hits")
    if err:
        st.info("No hit windows for this clip. Showing its ball contacts instead.")
        data, err = api_get(f"/clips/{clip}/contacts")
        if err:
            st.info("No contacts either.")
        else:
            st.dataframe(pd.DataFrame(data), width="stretch")
            st.caption("right_arm_reliable = False means the arm tracking at that "
                       "contact is not trustworthy, so don't read the angles.")
    else:
        st.dataframe(pd.DataFrame(data), width="stretch")
        st.caption("Window stats (degrees) around each detected hit.")

with tab_flags:
    data, err = api_get(f"/clips/{clip}/flags")
    if err:
        st.info(f"No flags for {clip} ({err})")
    else:
        st.write(f"**{data['n_hits']} hits**, flag threshold {data['floor_deg']} deg "
                 "from the median of the other hits.")
        if data["n_hits"] < 10:
            st.warning("Fewer than 10 hits, so the baseline is weak. "
                       "A flag here means 'different from the other hits', not 'a flaw'.")
        st.dataframe(pd.DataFrame(data["per_hit"]), use_container_width=True)
        if data["flags"]:
            st.dataframe(pd.DataFrame(data["flags"]), use_container_width=True)
        else:
            st.success("No flags at this threshold.")

with tab_angles:
    data, err = api_get(f"/clips/{clip}/angles")
    if err:
        st.info(f"No angles file for {clip} ({err})")
    else:
        df = pd.DataFrame(data)
        frame_col = next((c for c in df.columns if "frame" in c.lower()), df.columns[0])
        df = df.set_index(frame_col).select_dtypes("number")
        pick = [c for c in df.columns if c.startswith("hit_")] or list(df.columns[:3])
        chosen = st.multiselect("Angles to plot", list(df.columns), default=pick)
        if chosen:
            st.line_chart(df[chosen])
        st.caption("Degrees per frame. Single-frame values are noisy, so hits use windows.")

with tab_contacts:
    data, err = api_get(f"/clips/{clip}/contacts")
    if err:
        st.info(f"No ball contacts for {clip}. Ball tracking either wasn't run on this clip "
                "or wasn't reliable (smash1 has many shuttles on court, which confuses TrackNet), "
                "so hits come from wrist speed instead.")
    else:
        st.dataframe(pd.DataFrame(data), use_container_width=True)

with tab_images:
    names, err = api_get(f"/clips/{clip}/images")
    if err or not names:
        st.info("No images for this clip.")
    else:
        cols = st.columns(3)
        for i, name in enumerate(names):
            img = api_image(name)
            if img:
                cols[i % 3].image(img, caption=name, use_container_width=True)