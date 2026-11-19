"""CrimeWatch operator dashboard: upload CCTV clips and see which ones to review first.

Run from the project root:
    streamlit run src/crimewatch/app/streamlit_app.py

This file only lays out the page. The logic (scoring, ranking, blurring, the chart) lives in
crimewatch.app.pipeline and is tested in tests/test_app.py.
"""

import tempfile
from pathlib import Path

import streamlit as st

from crimewatch.app import pipeline
from crimewatch.app.dummy import DEMO_LABEL
from crimewatch.features import load_resnet18
from crimewatch.utils import get_device, set_seed

LIMITATIONS = f"""
- **Decision support only.** The ranking says which clips to look at first. It decides nothing:
  a human always reviews the clip before anyone acts.
- **A score is not proof of a crime.** A high score means the clip looks unusual to the model. The
  model makes mistakes both ways: false alarms and missed events.
- **No identification of people.** There is no face recognition, and every frame shown is pixelated.
- **Threshold.** Clips at or above it are flagged "Review first". With a trained model it starts at
  the threshold chosen on the validation set.
- **Clip score.** With the Frame CNN, a clip's crime probability is the average over all its frames
  (the aggregation that worked best on the validation set). This model averages over the whole
  clip, so a short incident inside a long clip can get a low score; review long clips segment by
  segment on the timeline.
- **Training data.** UCF-Crime is mostly US CCTV and YouTube footage, which may not look like a
  Spanish shopping centre.
- **Clips up to {pipeline.format_time(pipeline.MAX_CLIP_SECONDS)}** each.
"""
DEMO_LIMITATION = f"- **{DEMO_LABEL}:** with the DummyScorer, the scores are random.\n"  # only for the demo model

PRIVACY_NOTE = ("Privacy: each clip is processed in a temporary folder that is deleted right after scoring. Only "
                "the scores and the blurred frames stay in memory, for this browser session only.")


@st.cache_resource(show_spinner="Loading the feature extractor (ResNet-18)...")
def load_backbone():
    """ResNet-18 on the fastest device, loaded once for every session (st.cache_resource)."""
    device = get_device()
    return load_resnet18().to(device), device


@st.cache_resource(show_spinner="Loading the model...")
def load_scorer(name: str):
    """The selected model, loaded once and reused."""
    return pipeline.load_scorer(name)


def sidebar() -> tuple[str, float]:
    """Model selector, threshold slider and the limitations box. Returns (model name, threshold)."""
    with st.sidebar:
        st.header("Settings")
        model = st.selectbox("Model", pipeline.available_models(), format_func=pipeline.model_label)
        threshold = st.slider("Review threshold", 0.0, 1.0, pipeline.default_threshold(model), 0.01,
                              key=f"threshold_{model}",
                              help="Clips with a crime probability at or above this value are flagged 'Review first'.")
        with st.expander("How to read this / limitations", expanded=True):
            st.markdown(LIMITATIONS + (DEMO_LIMITATION if model == pipeline.DEMO_MODEL else ""))
    return model, threshold


def analyse(files, model: str) -> None:
    """Score every uploaded clip not seen yet with this model; results go to st.session_state."""
    results = st.session_state.setdefault("results", {})
    errors = st.session_state.setdefault("errors", {})
    todo = [f for f in files if (f.name, f.size, model) not in results | errors]
    if not todo:
        return
    scorer = load_scorer(model)
    # Only feature models need the ResNet-18 backbone; the frame CNN reads the frames itself.
    needs_features = getattr(scorer, "input_kind", "features") == "features"
    backbone, device = load_backbone() if needs_features else (None, None)
    with st.status(f"Analysing {len(todo)} clip(s)...", expanded=True) as status:
        for f in todo:
            key = (f.name, f.size, model)
            st.write(f"Scoring {f.name}")
            with tempfile.TemporaryDirectory(prefix="crimewatch_upload_") as tmp:  # deleted after scoring
                path = Path(tmp) / Path(f.name).name  # keep only the file name, never a path from the browser
                path.write_bytes(f.getbuffer())
                try:
                    results[key] = pipeline.score_video(path, scorer, backbone=backbone, device=device)
                except pipeline.ClipTooLongError as err:
                    errors[key] = str(err)
                except Exception as err:  # a broken or unreadable file must not stop the other clips
                    errors[key] = f"{f.name} could not be analysed: {type(err).__name__}: {str(err)[:200]}"
        status.update(label=f"Analysed {len(todo)} clip(s)", state="complete", expanded=False)


def forget_removed(keys: list[tuple]) -> None:
    """Drop results of clips that are no longer uploaded (or of another model), so nothing lingers in memory."""
    for store in ("results", "errors"):
        st.session_state[store] = {k: v for k, v in st.session_state.get(store, {}).items() if k in keys}


def show_ranking(clips: list[pipeline.ClipResult], threshold: float) -> None:
    """The main table: clips ranked by crime probability, with the 'Review first' flag."""
    table = pipeline.rank_clips(clips, threshold)
    n_flagged = int((table["Review first"] == pipeline.REVIEW_FLAG).sum())
    st.subheader(f"Ranking: {n_flagged} of {len(table)} clips to review first")
    st.dataframe(table, hide_index=True, width="stretch", column_config={
        "Crime probability": st.column_config.ProgressColumn(format=pipeline.PROB_FORMAT, min_value=0.0, max_value=1.0)})


def show_details(clips: list[pipeline.ClipResult], threshold: float) -> None:
    """One expander per clip, in ranked order: timeline of segment scores and 3 blurred keyframes."""
    st.subheader("Clip details")
    for rank, clip in enumerate(pipeline.sort_clips(clips), start=1):
        with st.expander(pipeline.clip_header(rank, clip, threshold), expanded=rank == 1):
            fig = pipeline.timeline_figure(clip, threshold)
            st.pyplot(fig, clear_figure=True, alt=f"Crime probability of each 8-second segment of {clip.name}")
            pipeline.plt.close(fig)
            top = clip.segments.iloc[clip.top_segment]
            st.markdown(f"**Most suspicious part: {pipeline.format_time(top.start_sec)}–"
                        f"{pipeline.format_time(top.end_sec)}.** Three frames from it, pixelated to hide every person:")
            for col, (t, img) in zip(st.columns(len(clip.keyframes)), clip.keyframes):
                col.image(img, caption=f"t = {pipeline.format_time(t)} (blurred)", width="stretch")


def main() -> None:
    """Lay out the page."""
    st.set_page_config(page_title="CrimeWatch: clip triage", layout="wide")
    set_seed(42)
    model, threshold = sidebar()
    st.title("CrimeWatch: which clips to review first")
    st.caption("Decision support for shopping-centre security operators. A person always reviews the clip.")
    if model == pipeline.DEMO_MODEL:
        st.error(f"**{DEMO_LABEL}.** This is the stand-in model, not the trained one: the scores below are random "
                 "(but smooth) and mean nothing. They only show how the dashboard works. Pick "
                 f"\"{pipeline.model_label(pipeline.CNN_MODEL)}\" in the sidebar for real scores.", icon="⚠️")
    elif problem := pipeline.model_problem(model):
        st.error(f"**{pipeline.model_label(model)} cannot run on this computer yet.** {problem} Meanwhile, "
                 f"pick \"{pipeline.DEMO_MODEL}\" in the sidebar to see how the dashboard works.")
        return

    if missing := pipeline.missing_tools():
        st.error(f"{' and '.join(missing)} not found. Start the app from the activated env: "
                 "`conda activate crimewatch`, then `streamlit run src/crimewatch/app/streamlit_app.py`.")
        return

    files = st.file_uploader(f"Upload CCTV clips (mp4 or avi, up to {pipeline.format_time(pipeline.MAX_CLIP_SECONDS)} each)",
                             type=["mp4", "avi"], accept_multiple_files=True)
    if not files:
        st.info("Upload one or several clips to rank them by how likely they contain a crime.")
        st.caption(PRIVACY_NOTE)
        return

    keys = [(f.name, f.size, model) for f in files]
    forget_removed(keys)
    try:
        analyse(files, model)
    except (KeyError, pipeline.ModelNotReadyError) as err:  # no loader yet, or files missing
        st.error(str(err))
        return
    for key in keys:
        if key in st.session_state["errors"]:
            st.warning(st.session_state["errors"][key])
    clips = [st.session_state["results"][k] for k in keys if k in st.session_state["results"]]
    if clips:
        show_ranking(clips, threshold)
        show_details(clips, threshold)
    st.caption(PRIVACY_NOTE)


main()
