"""
Forest Fire Detection: Streamlit app.

Binary image classifier (fire / no-fire) with Grad-CAM interpretability,
a live metrics dashboard read from results/*_metrics.json, and methodology notes.

Run with: streamlit run app/streamlit_app.py
"""

import json
import sys
from pathlib import Path

# Add src/ to Python path so we can import our modules
ROOT = Path(__file__).parent.parent
sys.path.insert(0, str(ROOT / "src"))

import streamlit as st
import torch
from PIL import Image

from predict import load_model, predict_image
from gradcam import generate_gradcam


# ---------------------------------------------------------------------------
# Configuration
# ---------------------------------------------------------------------------

st.set_page_config(
    page_title="Forest Fire Detection",
    page_icon="\U0001f525",
    layout="wide",
    initial_sidebar_state="expanded",
)

MODELS_DIR = ROOT / "models"
RESULTS_DIR = ROOT / "results"
HF_MODEL_REPO = "VaradHajare/forest-fire-detection-models"

# Restrained two-accent system: fire = warm red-orange, safe = green.
FIRE = "#e8590c"
SAFE = "#2f9e44"

MODELS = {
    "mobilenetv2": {
        "arch": "mobilenetv2", "ckpt": "mobilenetv2_frozen",
        "name": "MobileNetV2", "kind": "frozen",
        "blurb": "Lightweight pretrained backbone used as a frozen feature extractor.",
    },
    "resnet18_finetuned": {
        "arch": "resnet18", "ckpt": "resnet18_finetuned",
        "name": "ResNet18", "kind": "fine-tuned",
        "blurb": "Pretrained ResNet18 with its last residual block fine-tuned on fire images.",
    },
    "resnet18": {
        "arch": "resnet18", "ckpt": "resnet18_frozen",
        "name": "ResNet18", "kind": "frozen",
        "blurb": "Deep pretrained backbone used as a frozen feature extractor.",
    },
    "improved": {
        "arch": "improved", "ckpt": "improved_cnn",
        "name": "Improved CNN", "kind": "from scratch",
        "blurb": "5-block CNN with batch normalization, trained entirely from scratch.",
    },
    "baseline": {
        "arch": "baseline", "ckpt": "baseline_cnn",
        "name": "Baseline CNN", "kind": "from scratch",
        "blurb": "Simple 3-block CNN trained entirely from scratch.",
    },
}


def model_label(key):
    """Human-readable model name, e.g. 'ResNet18 (fine-tuned)'."""
    m = MODELS[key]
    return f'{m["name"]} ({m["kind"]})'


# ---------------------------------------------------------------------------
# Cached loaders
# ---------------------------------------------------------------------------

@st.cache_resource
def load_cached_model(checkpoint_path: str, arch: str, device_str: str):
    """Cache the model so it is not reloaded on every interaction."""
    return load_model(checkpoint_path, arch, device=torch.device(device_str))


@st.cache_data
def load_metrics(ckpt_stem: str):
    """Read a results/<model>_metrics.json file; None if missing/unreadable."""
    path = RESULTS_DIR / f"{ckpt_stem}_metrics.json"
    if not path.exists():
        return None
    try:
        return json.loads(path.read_text())
    except Exception:
        return None


@st.cache_data
def load_all_metrics():
    return {k: load_metrics(v["ckpt"]) for k, v in MODELS.items()}


def get_device():
    return torch.device("cuda" if torch.cuda.is_available() else "cpu")


@st.cache_resource(show_spinner="Downloading model checkpoint...")
def download_checkpoint(ckpt_stem: str):
    """Fetch a checkpoint from the Hugging Face Hub; None if unavailable."""
    try:
        from huggingface_hub import hf_hub_download
        return hf_hub_download(HF_MODEL_REPO, f"{ckpt_stem}_best.pth", local_dir=MODELS_DIR)
    except Exception:
        return None


def find_checkpoint(ckpt_stem: str):
    if MODELS_DIR.exists():
        matches = [p for p in sorted(MODELS_DIR.glob("*.pth")) if ckpt_stem in p.name.lower()]
        if matches:
            return str(matches[0])
    # Checkpoints are not in git; fall back to the hosted copies (used on Streamlit Cloud).
    return download_checkpoint(ckpt_stem)


# ---------------------------------------------------------------------------
# Styling
# ---------------------------------------------------------------------------

def inject_css():
    # Uses Streamlit's own theme variables so light and dark both work.
    st.markdown(f"""
    <style>
    .block-container {{ padding-top: 2.2rem; max-width: 1100px; }}

    .app-header h1 {{
        font-size: 2rem; font-weight: 700; letter-spacing: -0.02em;
        margin: 0 0 0.15rem 0;
    }}
    .app-header .tagline {{ opacity: 0.65; font-size: 1rem; margin: 0; }}
    .app-header .rule {{
        height: 3px; width: 64px; border-radius: 2px; margin-top: 0.9rem;
        background: linear-gradient(90deg, {FIRE}, {SAFE});
    }}

    .kpi {{
        border: 1px solid rgba(128,128,128,0.25); border-radius: 10px;
        padding: 0.9rem 1.1rem; height: 100%;
    }}
    .kpi .kpi-label {{
        font-size: 0.72rem; text-transform: uppercase; letter-spacing: 0.08em;
        opacity: 0.6; margin-bottom: 0.25rem;
    }}
    .kpi .kpi-value {{ font-size: 1.55rem; font-weight: 700; line-height: 1.1; }}
    .kpi .kpi-sub {{ font-size: 0.78rem; opacity: 0.6; margin-top: 0.2rem; }}

    .verdict {{
        border-radius: 12px; padding: 1.1rem 1.4rem;
        display: flex; align-items: center; gap: 1rem;
        border: 1px solid; margin: 0.4rem 0 1rem 0;
    }}
    .verdict.fire {{ border-color: {FIRE}66; background: {FIRE}14; }}
    .verdict.safe {{ border-color: {SAFE}66; background: {SAFE}14; }}
    .verdict .v-icon {{ font-size: 1.8rem; line-height: 1; }}
    .verdict .v-title {{ font-size: 1.25rem; font-weight: 700; margin: 0; }}
    .verdict.fire .v-title {{ color: {FIRE}; }}
    .verdict.safe .v-title {{ color: {SAFE}; }}
    .verdict .v-sub {{ font-size: 0.85rem; opacity: 0.7; margin: 0.1rem 0 0 0; }}

    .prob-row {{ margin: 0.35rem 0; }}
    .prob-row .prob-label {{
        display: flex; justify-content: space-between;
        font-size: 0.85rem; margin-bottom: 0.25rem;
    }}
    .prob-row .prob-track {{
        height: 8px; border-radius: 4px; background: rgba(128,128,128,0.18);
        overflow: hidden;
    }}
    .prob-row .prob-fill {{ height: 100%; border-radius: 4px; }}

    .footnote {{
        margin-top: 3rem; padding-top: 1rem;
        border-top: 1px solid rgba(128,128,128,0.25);
        font-size: 0.8rem; opacity: 0.65;
    }}

    .stTabs [data-baseweb="tab"] {{ font-size: 0.95rem; }}
    </style>
    """, unsafe_allow_html=True)


def kpi(label, value, sub=""):
    return (
        f'<div class="kpi"><div class="kpi-label">{label}</div>'
        f'<div class="kpi-value">{value}</div>'
        f'<div class="kpi-sub">{sub}</div></div>'
    )


def prob_bar(label, prob, color):
    return (
        f'<div class="prob-row"><div class="prob-label">'
        f'<span>{label}</span><span>{prob:.1%}</span></div>'
        f'<div class="prob-track"><div class="prob-fill" '
        f'style="width:{prob * 100:.1f}%;background:{color}"></div></div></div>'
    )


def show_image_if_exists(path: Path, caption: str):
    """Render a results image, or a quiet placeholder note if it is missing."""
    if path.exists():
        st.image(str(path), caption=caption, use_container_width=True)
    else:
        st.caption(f"({caption} not found, expected at `{path.relative_to(ROOT)}`)")


# ---------------------------------------------------------------------------
# Tab 1: Detect
# ---------------------------------------------------------------------------

def render_detect(model_key, checkpoint_path, show_gradcam, gradcam_method, device):
    info = MODELS[model_key]

    if checkpoint_path is None:
        st.warning(
            f"No checkpoint found for **{model_label(model_key)}** in `models/`. "
            "Train one first with `python src/train.py`, or pick another model "
            "in the sidebar."
        )
        return

    try:
        model = load_cached_model(checkpoint_path, info["arch"], str(device))
    except Exception as e:
        st.error(f"Could not load the model checkpoint: {e}")
        return

    uploaded = st.file_uploader(
        "Upload a forest or landscape image",
        type=["jpg", "jpeg", "png", "bmp"],
        help="Outdoor forest / landscape images work best (the model was trained on them).",
    )

    if uploaded is None:
        st.info(
            "Drop an image above to run detection. You'll get a verdict, "
            "a confidence breakdown, and a Grad-CAM heatmap showing where "
            "the model looked."
        )
        return

    image = Image.open(uploaded).convert("RGB")

    with st.spinner("Analyzing image..."):
        temp_path = Path(__file__).parent / "temp_upload.jpg"
        image.save(temp_path)

        class_name, confidence, probabilities = predict_image(model, str(temp_path), device)

        overlay = None
        cam_error = None
        if show_gradcam:
            try:
                _, _, overlay, _ = generate_gradcam(
                    model, str(temp_path), info["arch"], device, gradcam_method
                )
            except Exception as e:
                cam_error = str(e)

        if temp_path.exists():
            temp_path.unlink()

    # --- Verdict card ---
    is_fire = class_name == "fire"
    v_class = "fire" if is_fire else "safe"
    v_icon = "\U0001f525" if is_fire else "\U0001f332"
    v_title = "Fire detected" if is_fire else "No fire detected"
    st.markdown(
        f"""
        <div class="verdict {v_class}">
          <div class="v-icon">{v_icon}</div>
          <div>
            <p class="v-title">{v_title}</p>
            <p class="v-sub">{confidence:.1%} confidence using {model_label(model_key)}</p>
          </div>
        </div>
        """,
        unsafe_allow_html=True,
    )

    # --- Images side by side ---
    col1, col2 = st.columns(2, gap="medium")
    with col1:
        st.image(image, caption="Uploaded image", use_container_width=True)
    with col2:
        if overlay is not None:
            st.image(overlay, caption=f"Model attention ({gradcam_method})",
                     use_container_width=True)
        elif cam_error:
            st.warning(f"Could not generate Grad-CAM: {cam_error}")
        else:
            st.info("Enable Grad-CAM in the sidebar to see where the model looks.")

    # --- Probabilities ---
    st.markdown("##### Class probabilities")
    bars = "".join(
        prob_bar("\U0001f525 Fire" if name == "fire" else "\U0001f332 No fire",
                 prob, FIRE if name == "fire" else SAFE)
        for name, prob in probabilities.items()
    )
    st.markdown(bars, unsafe_allow_html=True)

    with st.expander("Prediction details"):
        st.markdown(
            f"""
            - **Model**: {model_label(model_key)}. {info['blurb']}
            - **Checkpoint**: `{Path(checkpoint_path).name}`
            - **Device**: `{device}`
            - **Input image**: {image.size[0]} x {image.size[1]} px (resized to 224 x 224)

            This model was trained on the DeepFire dataset for educational purposes
            and should not be used as a sole fire-detection system in production.
            """
        )


# ---------------------------------------------------------------------------
# Tab 2: Model Performance
# ---------------------------------------------------------------------------

def render_performance(model_key):
    info = MODELS[model_key]
    metrics = load_metrics(info["ckpt"])

    st.markdown(f"#### {model_label(model_key)}")
    st.caption(info["blurb"])

    if metrics is None:
        st.warning(
            f"Metrics file `results/{info['ckpt']}_metrics.json` not found. "
            "Run `python src/evaluate.py` to generate it."
        )
    else:
        acc = metrics.get("accuracy")
        ci = metrics.get("accuracy_ci95", [None, None])
        auc = metrics.get("roc_auc")
        fire = metrics.get("per_class", {}).get("fire", {})
        n = metrics.get("n_test", "?")

        c1, c2, c3, c4 = st.columns(4, gap="small")
        c1.markdown(kpi("Test accuracy", f"{acc:.1%}" if acc else "N/A",
                        f"95% CI {ci[0]:.1%} to {ci[1]:.1%}" if ci[0] else ""),
                    unsafe_allow_html=True)
        c2.markdown(kpi("ROC-AUC", f"{auc:.4f}" if auc else "N/A", f"n = {n} test images"),
                    unsafe_allow_html=True)
        c3.markdown(kpi("Fire recall", f"{fire.get('recall', 0):.1%}" if fire else "N/A",
                        "share of real fires caught"), unsafe_allow_html=True)
        c4.markdown(kpi("Fire precision", f"{fire.get('precision', 0):.1%}" if fire else "N/A",
                        "share of fire calls correct"), unsafe_allow_html=True)

        st.caption(
            f"The test set has only {n} images, so accuracy differences of 1 to 2 points "
            "are within sampling noise. The confidence interval above matters more "
            "than the point estimate."
        )

    st.markdown("")
    col1, col2 = st.columns(2, gap="medium")
    with col1:
        show_image_if_exists(RESULTS_DIR / f"{info['ckpt']}_confusion_matrix.png",
                             "Confusion matrix")
    with col2:
        show_image_if_exists(RESULTS_DIR / f"{info['ckpt']}_roc_curve.png", "ROC curve")

    st.markdown("---")
    st.markdown("#### All models compared")

    all_metrics = load_all_metrics()
    rows = []
    for key, m in all_metrics.items():
        if m is None:
            continue
        ci = m.get("accuracy_ci95", [0, 0])
        rows.append({
            "Model": model_label(key),
            "Accuracy": f"{m['accuracy']:.1%}",
            "95% CI": f"{ci[0]:.1%} to {ci[1]:.1%}",
            "ROC-AUC": f"{m['roc_auc']:.4f}",
            "Fire recall": f"{m['per_class']['fire']['recall']:.1%}",
        })
    if rows:
        st.dataframe(rows, use_container_width=True, hide_index=True)
        st.caption(
            "The three transfer-learning models' confidence intervals overlap "
            "substantially, so they are not statistically distinguishable on this "
            "test set. The robust conclusions: transfer learning clearly beats "
            "the from-scratch CNNs, and fine-tuning improves fire recall."
        )
    else:
        st.caption("No metrics files found in `results/`.")

    show_image_if_exists(RESULTS_DIR / "model_comparison.png", "Model comparison")


# ---------------------------------------------------------------------------
# Tab 3: Interpretability
# ---------------------------------------------------------------------------

def render_interpretability():
    st.markdown("#### Why trust the prediction?")
    st.markdown(
        """
        **Grad-CAM** highlights the image regions that most influenced the model's
        decision, by weighting the last convolutional layer's activations by their
        gradients. **EigenCAM** instead takes the principal component of those
        activations; it is class-agnostic and often produces cleaner, sharper maps.

        For this task, the heatmaps confirm the models attend to **flames and smoke
        plumes** rather than background artifacts, and in failure cases they show
        exactly what fooled them.
        """
    )

    galleries = [
        ("gradcam_true_positives.png", "True positives: fires correctly detected"),
        ("gradcam_true_negatives.png", "True negatives: no-fire correctly identified"),
        ("gradcam_false_positives.png", "False positives: false alarms"),
        ("gradcam_false_negatives.png", "False negatives: missed fires"),
    ]
    available = [(f, c) for f, c in galleries if (RESULTS_DIR / f).exists()]
    if available:
        tabs = st.tabs([c.split(": ")[0] for _, c in available])
        for tab, (fname, caption) in zip(tabs, available):
            with tab:
                st.image(str(RESULTS_DIR / fname), caption=caption,
                         use_container_width=True)
    else:
        st.caption(
            "Grad-CAM galleries not found in `results/`. Generate them with "
            "`python src/gradcam.py --checkpoint models/<ckpt>.pth`."
        )

    st.markdown("---")
    st.markdown("#### Hard cases: where the models struggle")
    hard = load_metrics("hard_cases")  # results/hard_cases_metrics.json
    if hard:
        ci = hard.get("accuracy_ci95", [0, 0])
        c1, c2, c3 = st.columns(3, gap="small")
        c1.markdown(kpi("Hard-case accuracy", f"{hard['accuracy']:.0%}",
                        f"95% CI {ci[0]:.0%} to {ci[1]:.0%}, n = {hard['n']}"),
                    unsafe_allow_html=True)
        c2.markdown(kpi("Fire recall", f"{hard['fire_recall']:.0%}",
                        "on mined hard cases"), unsafe_allow_html=True)
        c3.markdown(kpi("No-fire specificity", f"{hard['nofire_specificity']:.0%}",
                        "red foliage is the main trap"), unsafe_allow_html=True)
        st.caption(
            "Hard cases are mined by running all checkpoints over the splits and "
            "keeping images with errors, model disagreement, or low-margin calls. "
            "Accuracy drops from ~99% to ~86%. The most confident mistakes are red "
            "autumn foliage called fire, and flames missed when attention lands on "
            "tree trunks."
        )
    show_image_if_exists(RESULTS_DIR / "hard_cases_failures.png",
                         "Most confident hard-case failures")


# ---------------------------------------------------------------------------
# Tab 4: About / Methodology
# ---------------------------------------------------------------------------

def render_about():
    col1, col2 = st.columns([3, 2], gap="large")
    with col1:
        st.markdown("#### Methodology")
        st.markdown(
            """
            - **Dataset**: [DeepFire](https://www.kaggle.com/datasets/alik05/forest-fire-dataset):
              1,900 images, perfectly balanced (950 fire / 950 no-fire), split 70/15/15
              into train/val/test with ImageNet normalization and augmentation
              (random rotations, crops, color jitter).
            - **From-scratch baselines**: a 3-block CNN and a deeper 5-block CNN with
              batch normalization establish what's achievable without pretraining.
            - **Transfer learning**: ImageNet-pretrained ResNet18 and MobileNetV2 used
              as frozen feature extractors with a new 2-class head; ResNet18 gets a
              stage-2 pass that unfreezes the last residual block at a low learning rate.
            - **Evaluation**: accuracy with 95% confidence intervals, ROC-AUC,
              per-class precision/recall/F1, confusion matrices, plus a mined
              hard-case set to probe realistic failure modes.
            - **Interpretability**: Grad-CAM and EigenCAM heatmaps verify the models
              attend to flames and smoke rather than background artifacts.
            """
        )
    with col2:
        st.markdown("#### Limitations")
        st.warning(
            """
            **Educational project, not for production use.**

            - Trained on one curated dataset; real-world imagery is far more varied.
            - Known failure modes: **red autumn foliage** and **twilight skies** read
              as fire; small or partly occluded flames can be missed.
            - The 286-image test set means model rankings are within sampling noise.
            - A deployed system would need smoke-only detection, video, and
              geographically diverse training data.
            """
        )
        st.markdown("#### Stack")
        st.markdown("PyTorch, torchvision, pytorch-grad-cam, and Streamlit.")


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

def main():
    inject_css()

    # --- Sidebar ---
    with st.sidebar:
        st.markdown("### Settings")
        model_key = st.selectbox(
            "Model",
            list(MODELS.keys()),
            index=0,
            format_func=model_label,
        )
        st.caption(MODELS[model_key]["blurb"])

        checkpoint_path = find_checkpoint(MODELS[model_key]["ckpt"])
        if checkpoint_path:
            st.caption(f"Checkpoint: `{Path(checkpoint_path).name}`")
        else:
            st.caption("\u26a0\ufe0f No checkpoint found in `models/`")

        st.markdown("---")
        show_gradcam = st.toggle("Grad-CAM visualization", value=True)
        gradcam_method = st.selectbox(
            "CAM method",
            ["gradcam", "eigencam"],
            index=0,
            format_func=lambda m: "Grad-CAM (standard)" if m == "gradcam"
                                  else "EigenCAM (cleaner maps)",
            disabled=not show_gradcam,
        )

        device = get_device()
        st.markdown("---")
        st.caption(f"Running on `{device}`, inputs resized to 224 x 224.")

    # --- Header ---
    metrics = load_metrics(MODELS[model_key]["ckpt"])
    st.markdown(
        """
        <div class="app-header">
          <h1>\U0001f525 Forest Fire Detection</h1>
          <p class="tagline">Binary image classification with CNNs and transfer
          learning, with Grad-CAM interpretability. Trained on the DeepFire dataset.</p>
          <div class="rule"></div>
        </div>
        """,
        unsafe_allow_html=True,
    )
    st.markdown("")

    # Headline KPI tiles for the currently selected model
    if metrics:
        ci = metrics.get("accuracy_ci95", [0, 0])
        c1, c2, c3, c4 = st.columns(4, gap="small")
        c1.markdown(kpi("Selected model", MODELS[model_key]["name"],
                        MODELS[model_key]["kind"]),
                    unsafe_allow_html=True)
        c2.markdown(kpi("Test accuracy", f"{metrics['accuracy']:.1%}",
                        f"95% CI {ci[0]:.1%} to {ci[1]:.1%}"), unsafe_allow_html=True)
        c3.markdown(kpi("ROC-AUC", f"{metrics['roc_auc']:.4f}",
                        f"n = {metrics.get('n_test', '?')} test images"),
                    unsafe_allow_html=True)
        c4.markdown(kpi("Fire recall",
                        f"{metrics['per_class']['fire']['recall']:.1%}",
                        "share of real fires caught"), unsafe_allow_html=True)
        st.markdown("")

    # --- Tabs ---
    tab_detect, tab_perf, tab_interp, tab_about = st.tabs(
        ["\U0001f50d  Detect", "\U0001f4ca  Model Performance",
         "\U0001f9e0  Interpretability", "\U0001f4d8  About"]
    )

    with tab_detect:
        render_detect(model_key, checkpoint_path, show_gradcam, gradcam_method,
                      get_device())
    with tab_perf:
        render_performance(model_key)
    with tab_interp:
        render_interpretability()
    with tab_about:
        render_about()

    # --- Footer ---
    st.markdown(
        """
        <div class="footnote">
          Trained on the <a href="https://www.kaggle.com/datasets/alik05/forest-fire-dataset"
          target="_blank">DeepFire dataset</a> (1,900 images).
          <a href="https://github.com/VaradHajare/Forest-Fire-Detection-using-Deep-Learning"
          target="_blank">Source on GitHub</a>.
          Educational project, not a production fire-detection system.
        </div>
        """,
        unsafe_allow_html=True,
    )


if __name__ == "__main__":
    main()
