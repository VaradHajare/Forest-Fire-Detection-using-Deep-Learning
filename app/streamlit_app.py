"""
Forest Fire Detection: Streamlit app.

Binary image classifier (fire / no-fire) with Grad-CAM interpretability,
adjustable alert threshold, Custom + Pretrained ensemble mode, batch & video
inference, latency benchmarks, and OOD lighting stress-test results.

Run with: streamlit run app/streamlit_app.py
"""

import csv
import io
import json
import sys
import tempfile
from pathlib import Path

ROOT = Path(__file__).parent.parent
sys.path.insert(0, str(ROOT / "src"))

import numpy as np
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
    layout="wide",
    initial_sidebar_state="expanded",
)

MODELS_DIR = ROOT / "models"
RESULTS_DIR = ROOT / "results"
SAMPLES_DIR = Path(__file__).parent / "samples"
HF_MODEL_REPO = "VaradHajare/forest-fire-detection-models"

FIRE = "#d9480f"
SAFE = "#2b8a3e"
REVIEW = "#c9820a"

SAMPLE_IMAGES = [
    {
        "id": "fire",
        "title": "Forest fire",
        "caption": "Active flames behind pine trees",
        "path": SAMPLES_DIR / "sample_fire.jpg",
    },
    {
        "id": "forest",
        "title": "Safe forest",
        "caption": "Clear daylight mountain forest",
        "path": SAMPLES_DIR / "sample_forest.jpg",
    },
    {
        "id": "tricky",
        "title": "Red flowers (no fire)",
        "caption": "Red hillside to test false alarms",
        "path": SAMPLES_DIR / "sample_tricky_red.jpg",
    },
]

MODELS = {
    "improved": {
        "arch": "improved",
        "ckpt": "improved_cnn",
        "name": "Improved CNN",
        "kind": "custom",
        "origin": "custom",
        "origin_text": "Built from scratch",
        "arch_summary": "Multi-scale stem -> 4 residual CBAM stages (48 to 384) -> dual pooling",
        "training_scope": "All weights trained from scratch on DeepFire with sun-glare and MixUp/CutMix.",
        "short_scope": "All weights trained from scratch",
        "total_params": "7.93M",
        "trainable_params": "7.93M",
        "trainable_pct": "100%",
        "blurb": (
            "Custom multi-scale residual CNN with channel and spatial attention (CBAM), "
            "designed and trained from scratch in src/model.py."
        ),
    },
    "baseline": {
        "arch": "baseline",
        "ckpt": "baseline_cnn",
        "name": "Baseline CNN",
        "kind": "custom",
        "origin": "custom",
        "origin_text": "Built from scratch",
        "arch_summary": "4 residual SE stages (32 to 256) -> dual pooling",
        "training_scope": "All weights trained from scratch on DeepFire with sun-glare and MixUp/CutMix.",
        "short_scope": "All weights trained from scratch",
        "total_params": "2.03M",
        "trainable_params": "2.03M",
        "trainable_pct": "100%",
        "blurb": (
            "Compact 4-stage custom residual CNN with Squeeze-and-Excitation attention, "
            "designed and trained from scratch in src/model.py."
        ),
    },
    "resnet18_finetuned": {
        "arch": "resnet18",
        "ckpt": "resnet18_finetuned",
        "name": "ResNet18",
        "kind": "fine-tuned",
        "origin": "pretrained",
        "origin_text": "Pretrained (ImageNet)",
        "arch_summary": "torchvision ResNet18 (18-layer residual network)",
        "training_scope": "Early layers frozen; final two stages (layer3, layer4) and 2-class head fine-tuned.",
        "short_scope": "Last 2 stages + head fine-tuned",
        "total_params": "11.18M",
        "trainable_params": "10.49M",
        "trainable_pct": "93.9%",
        "blurb": (
            "Existing ImageNet-pretrained ResNet18 with a new 2-class head and its last "
            "two residual stages fine-tuned on fire images."
        ),
    },
    "mobilenetv2": {
        "arch": "mobilenetv2",
        "ckpt": "mobilenetv2_frozen",
        "name": "MobileNetV2",
        "kind": "frozen",
        "origin": "pretrained",
        "origin_text": "Pretrained (ImageNet)",
        "arch_summary": "torchvision MobileNetV2 (lightweight mobile CNN)",
        "training_scope": "ImageNet backbone frozen; only the new 2-class head trained.",
        "short_scope": "Backbone frozen; head trained",
        "total_params": "2.23M",
        "trainable_params": "2.56K",
        "trainable_pct": "0.12%",
        "blurb": (
            "Existing ImageNet-pretrained MobileNetV2 used as a frozen feature extractor "
            "with a newly trained 2-class classifier head."
        ),
    },
    "resnet18": {
        "arch": "resnet18",
        "ckpt": "resnet18_frozen",
        "name": "ResNet18",
        "kind": "frozen",
        "origin": "pretrained",
        "origin_text": "Pretrained (ImageNet)",
        "arch_summary": "torchvision ResNet18 (18-layer residual network)",
        "training_scope": "ImageNet backbone frozen; only the new 2-class head trained.",
        "short_scope": "Backbone frozen; head trained",
        "total_params": "11.18M",
        "trainable_params": "1.03K",
        "trainable_pct": "0.01%",
        "blurb": (
            "Existing ImageNet-pretrained ResNet18 used as a frozen feature extractor "
            "with only the new 2-class linear head trained."
        ),
    },
}

MODEL_GROUPS = [
    ("all", "All models"),
    ("custom", "Custom (built from scratch)"),
    ("pretrained", "Pretrained (ImageNet)"),
]

CKPT_TO_DISPLAY = {
    "improved_cnn": "Improved CNN (custom)",
    "baseline_cnn": "Baseline CNN (custom)",
    "resnet18_finetuned": "ResNet18 (fine-tuned)",
    "mobilenetv2_frozen": "MobileNetV2 (frozen)",
    "resnet18_frozen": "ResNet18 (frozen)",
    "ensemble_custom_pretrained": "Ensemble (Improved CNN + ResNet18)",
}


def model_label(key):
    m = MODELS[key]
    return f'{m["name"]} ({m["kind"]})'


# ---------------------------------------------------------------------------
# Cached loaders
# ---------------------------------------------------------------------------

@st.cache_resource
def load_cached_model(checkpoint_path: str, arch: str, device_str: str):
    return load_model(checkpoint_path, arch, device=torch.device(device_str))


@st.cache_data
def load_json_result(filename: str):
    path = RESULTS_DIR / filename
    if not path.exists():
        return None
    try:
        return json.loads(path.read_text())
    except Exception:
        return None


def load_metrics(ckpt_stem: str):
    return load_json_result(f"{ckpt_stem}_metrics.json")


@st.cache_data
def load_all_metrics():
    return {k: load_metrics(v["ckpt"]) for k, v in MODELS.items()}


def get_device():
    return torch.device("cuda" if torch.cuda.is_available() else "cpu")


@st.cache_resource(show_spinner="Downloading model checkpoint...")
def download_checkpoint(ckpt_stem: str):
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
    return download_checkpoint(ckpt_stem)


# ---------------------------------------------------------------------------
# Prediction helpers (single model & ensemble + threshold / uncertainty)
# ---------------------------------------------------------------------------

def classify_with_threshold(fire_prob: float, threshold: float, disagreed: bool = False):
    """
    Returns (status_key, title, is_uncertain) using the alert threshold and a
    +/-0.12 borderline review band (or ensemble disagreement).
    """
    is_fire = fire_prob >= threshold
    borderline = abs(fire_prob - threshold) < 0.12
    if disagreed or borderline:
        return "review", "Needs review (uncertain)", True
    if is_fire:
        return "fire", "Fire detected", False
    return "safe", "No fire detected", False


def run_inference_on_path(image_path: str, model_key: str, checkpoint_path: str,
                          use_ensemble: bool, threshold: float, device):
    """Runs either the active model or the Custom+Pretrained ensemble on one image path."""
    if not use_ensemble:
        info = MODELS[model_key]
        model = load_cached_model(checkpoint_path, info["arch"], str(device))
        _, _, probs = predict_image(model, image_path, device)
        fire_p = probs["fire"]
        status, title, uncertain = classify_with_threshold(fire_p, threshold, disagreed=False)
        return {
            "fire_prob": fire_p,
            "nofire_prob": probs["nofire"],
            "status": status,
            "title": title,
            "uncertain": uncertain,
            "disagreed": False,
            "model_used": model_label(model_key),
            "origin_used": info["origin_text"],
            "cam_model": model,
            "cam_arch": info["arch"],
            "member_probs": None,
        }

    # Ensemble: Improved CNN (custom) + ResNet18 (fine-tuned)
    imp_ckpt = find_checkpoint("improved_cnn")
    r18_ckpt = find_checkpoint("resnet18_finetuned")
    if imp_ckpt is None or r18_ckpt is None:
        raise RuntimeError("Ensemble requires both improved_cnn and resnet18_finetuned checkpoints.")

    imp_model = load_cached_model(imp_ckpt, "improved", str(device))
    r18_model = load_cached_model(r18_ckpt, "resnet18", str(device))

    _, _, p_imp = predict_image(imp_model, image_path, device)
    _, _, p_r18 = predict_image(r18_model, image_path, device)

    fire_p = 0.5 * (p_imp["fire"] + p_r18["fire"])
    nofire_p = 1.0 - fire_p
    disagreed = (p_imp["fire"] >= threshold) != (p_r18["fire"] >= threshold)
    status, title, uncertain = classify_with_threshold(fire_p, threshold, disagreed=disagreed)
    return {
        "fire_prob": fire_p,
        "nofire_prob": nofire_p,
        "status": status,
        "title": title,
        "uncertain": uncertain,
        "disagreed": disagreed,
        "model_used": "Ensemble (Improved CNN + ResNet18 fine-tuned)",
        "origin_used": "Custom + Pretrained",
        "cam_model": imp_model,
        "cam_arch": "improved",
        "member_probs": {
            "Improved CNN (custom)": p_imp["fire"],
            "ResNet18 (fine-tuned)": p_r18["fire"],
        },
    }


# ---------------------------------------------------------------------------
# Minimal, calm CSS
# ---------------------------------------------------------------------------

def inject_css():
    st.markdown(f"""
<style>
.block-container {{ padding-top: 1.8rem; max-width: 1060px; }}

.header-title {{
    font-size: 1.85rem; font-weight: 700; letter-spacing: -0.02em;
    margin: 0 0 0.2rem 0;
}}
.header-sub {{
    font-size: 0.96rem; opacity: 0.72; margin: 0 0 0.6rem 0;
}}

.verdict-bar {{
    border-left: 4px solid; border-radius: 6px;
    padding: 0.85rem 1.1rem; margin: 0.35rem 0 1rem 0;
    background: rgba(128,128,128,0.06);
}}
.verdict-bar.fire {{ border-left-color: {FIRE}; }}
.verdict-bar.safe {{ border-left-color: {SAFE}; }}
.verdict-bar.review {{ border-left-color: {REVIEW}; }}
.verdict-title {{ font-size: 1.2rem; font-weight: 700; margin: 0; }}
.verdict-bar.fire .verdict-title {{ color: {FIRE}; }}
.verdict-bar.safe .verdict-title {{ color: {SAFE}; }}
.verdict-bar.review .verdict-title {{ color: {REVIEW}; }}
.verdict-meta {{ font-size: 0.86rem; opacity: 0.74; margin: 0.2rem 0 0 0; }}

.prob-row {{ margin: 0.4rem 0; }}
.prob-label {{
    display: flex; justify-content: space-between;
    font-size: 0.88rem; margin-bottom: 0.2rem;
}}
.prob-track {{
    height: 7px; border-radius: 4px; background: rgba(128,128,128,0.18);
    overflow: hidden;
}}
.prob-fill {{ height: 100%; border-radius: 4px; }}

.metric-grid {{
    display: grid; grid-template-columns: repeat(4, 1fr);
    gap: 0.75rem; margin: 0.6rem 0 0.5rem 0;
}}
.metric-grid-3 {{
    display: grid; grid-template-columns: repeat(3, 1fr);
    gap: 0.75rem; margin: 0.5rem 0 0.6rem 0;
}}
@media (max-width: 820px) {{
    .metric-grid, .metric-grid-3 {{ grid-template-columns: repeat(2, 1fr); }}
}}
.metric-box {{
    border: 1px solid rgba(128,128,128,0.22); border-radius: 8px;
    padding: 0.8rem 0.95rem;
}}
.metric-label {{ font-size: 0.76rem; opacity: 0.65; margin-bottom: 0.2rem; }}
.metric-val {{ font-size: 1.38rem; font-weight: 700; line-height: 1.15; }}
.metric-sub {{ font-size: 0.76rem; opacity: 0.65; margin-top: 0.2rem; }}

.model-row {{
    padding: 0.85rem 0; border-bottom: 1px solid rgba(128,128,128,0.18);
}}
.model-row:last-child {{ border-bottom: none; }}
.model-row-head {{
    display: flex; justify-content: space-between; flex-wrap: wrap;
    gap: 0.5rem; margin-bottom: 0.25rem;
}}
.model-row-name {{ font-weight: 600; font-size: 0.98rem; }}
.model-row-score {{ font-size: 0.88rem; opacity: 0.8; }}
.model-row-desc {{ font-size: 0.87rem; opacity: 0.78; margin: 0.15rem 0 0.3rem 0; }}
.model-row-meta {{ font-size: 0.80rem; opacity: 0.65; }}

.footnote {{
    margin-top: 2.8rem; padding-top: 0.9rem;
    border-top: 1px solid rgba(128,128,128,0.2);
    font-size: 0.80rem; opacity: 0.65;
}}
</style>
""", unsafe_allow_html=True)


def metric_box(label, value, sub=""):
    return (
        f'<div class="metric-box">'
        f'<div class="metric-label">{label}</div>'
        f'<div class="metric-val">{value}</div>'
        f'<div class="metric-sub">{sub}</div>'
        f'</div>'
    )


def prob_bar(label, prob, color):
    return (
        f'<div class="prob-row"><div class="prob-label">'
        f'<span>{label}</span><span>{prob:.1%}</span></div>'
        f'<div class="prob-track"><div class="prob-fill" '
        f'style="width:{prob * 100:.1f}%;background:{color}"></div></div></div>'
    )


def show_image_if_exists(path: Path, caption: str):
    if path.exists():
        st.image(str(path), caption=caption, use_container_width=True)
    else:
        st.caption(f"{caption} not found at `{path.relative_to(ROOT)}`.")


# ---------------------------------------------------------------------------
# First-time User Tutorial (Dialog)
# ---------------------------------------------------------------------------

@st.dialog("Quick tour")
def show_tutorial_dialog():
    step = st.session_state.get("tour_step", 0)

    steps = [
        (
            "1 of 3 — Start with a photo, batch, or video",
            "Upload a forest photo in the **Detect** tab, switch to **Batch images** or "
            "**Video clip**, or click one of the three built-in sample photos to test immediately.",
        ),
        (
            "2 of 3 — Read the verdict, threshold, and heatmap",
            "Each image gets a **Fire**, **No fire**, or **Needs review** verdict based on the "
            "alert threshold in the sidebar. Warm red/yellow regions on the **Grad-CAM heatmap** "
            "show where the model focused; cool blue areas were ignored.",
        ),
        (
            "3 of 3 — Custom models, pretrained models, and ensemble",
            "Use the sidebar to switch between the **2 custom CNNs** built from scratch "
            "(`Improved CNN`, `Baseline CNN`), the **3 pretrained ImageNet models**, or enable "
            "**Ensemble mode** to combine both and flag disagreements.",
        ),
    ]

    title, body = steps[step]
    st.markdown(f"#### {title}")
    st.markdown(body)
    st.markdown("")

    c1, c2, c3 = st.columns([1, 1, 1.3])
    with c1:
        if step == 0:
            if st.button("Skip", use_container_width=True):
                st.session_state.tour_seen = True
                st.session_state.open_tour = False
                st.rerun()
        else:
            if st.button("Back", use_container_width=True):
                st.session_state.tour_step = step - 1
                st.rerun()
    with c2:
        if step < len(steps) - 1:
            if st.button("Next", type="primary", use_container_width=True):
                st.session_state.tour_step = step + 1
                st.rerun()
        else:
            if st.button("Done", use_container_width=True):
                st.session_state.tour_seen = True
                st.session_state.open_tour = False
                st.rerun()
    with c3:
        if st.button("Try a sample photo", type="primary" if step == len(steps) - 1 else "secondary",
                     use_container_width=True):
            st.session_state.tour_seen = True
            st.session_state.open_tour = False
            st.session_state.active_sample_id = "fire"
            st.session_state.first_tip_shown = False
            st.rerun()


# ---------------------------------------------------------------------------
# Tab 1: Detect (Single Image, Batch Images, Video Clip)
# ---------------------------------------------------------------------------

def render_single_detect(model_key, checkpoint_path, use_ensemble, threshold,
                         show_gradcam, gradcam_method, device, show_tips):
    uploaded = st.file_uploader(
        "Upload a forest or landscape photo",
        type=["jpg", "jpeg", "png", "bmp"],
    )

    image = None
    source_label = None
    if uploaded is not None:
        image = Image.open(uploaded).convert("RGB")
        source_label = uploaded.name
        st.session_state.active_sample_id = None
    else:
        sample_id = st.session_state.get("active_sample_id")
        if sample_id:
            match = next((s for s in SAMPLE_IMAGES if s["id"] == sample_id), None)
            if match and match["path"].exists():
                image = Image.open(match["path"]).convert("RGB")
                source_label = match["title"]

    if image is None:
        available = [s for s in SAMPLE_IMAGES if s["path"].exists()]
        if available:
            st.markdown("##### Or try a sample photo")
            cols = st.columns(len(available), gap="medium")
            for col, sample in zip(cols, available):
                with col:
                    st.image(str(sample["path"]), caption=sample["caption"], use_container_width=True)
                    if st.button(sample["title"], key=f"sample_{sample['id']}", use_container_width=True):
                        st.session_state.active_sample_id = sample["id"]
                        st.session_state.first_tip_shown = False
                        st.rerun()
        return

    if uploaded is None and st.session_state.get("active_sample_id"):
        bar_l, bar_r = st.columns([4, 1.2], vertical_alignment="center")
        with bar_l:
            st.caption(f"Sample photo: **{source_label}** — upload your own image above anytime.")
        with bar_r:
            if st.button("Clear sample", use_container_width=True):
                st.session_state.active_sample_id = None
                st.rerun()

    temp_path = Path(__file__).parent / "temp_upload.jpg"
    with st.spinner("Running prediction..."):
        image.save(temp_path)
        try:
            res = run_inference_on_path(
                str(temp_path), model_key, checkpoint_path, use_ensemble, threshold, device
            )
        except Exception as e:
            st.error(f"Could not run inference: {e}")
            if temp_path.exists():
                temp_path.unlink()
            return

        overlay = None
        cam_error = None
        if show_gradcam:
            try:
                _, _, overlay, _ = generate_gradcam(
                    res["cam_model"], str(temp_path), res["cam_arch"], device, gradcam_method
                )
            except Exception as e:
                cam_error = str(e)

    if show_tips and not st.session_state.get("first_tip_shown", False):
        st.toast("Click 'How to read this' next to the verdict for a quick guide to your first result.")
        st.session_state.first_tip_shown = True

    # Verdict bar + single clean help popover
    display_pct = res["fire_prob"] if res["fire_prob"] >= threshold else res["nofire_prob"]
    extra_meta = ""
    if res["member_probs"]:
        imp_p = res["member_probs"]["Improved CNN (custom)"]
        r18_p = res["member_probs"]["ResNet18 (fine-tuned)"]
        extra_meta = f" &middot; Improved CNN: {imp_p:.1%} fire, ResNet18: {r18_p:.1%} fire"

    v_col, help_col = st.columns([4.2, 1.3], vertical_alignment="center")
    with v_col:
        st.markdown(
            f'<div class="verdict-bar {res["status"]}">'
            f'<p class="verdict-title">{res["title"]} ({display_pct:.1%})</p>'
            f'<p class="verdict-meta">{res["model_used"]} &middot; {res["origin_used"]} '
            f'&middot; threshold {threshold:.0%}{extra_meta}</p>'
            f'</div>',
            unsafe_allow_html=True,
        )
    with help_col:
        if show_tips:
            with st.popover("How to read this", use_container_width=True):
                st.markdown(
                    f"**Verdict:** `{res['model_used']}` scored this image "
                    f"**{res['fire_prob']:.1%} fire** vs. a **{threshold:.0%} alert threshold**.\n\n"
                    "**Needs review:** Shown when the fire score is within 12 points of the threshold "
                    "or when the ensemble's custom and pretrained models disagree.\n\n"
                    "**Heatmap:** Warm red/yellow regions drove the decision; blue regions were ignored."
                )

    col1, col2 = st.columns(2, gap="medium")
    with col1:
        st.image(image, caption=f"Original ({source_label})", use_container_width=True)
    with col2:
        if overlay is not None:
            cam_name = "Grad-CAM" if gradcam_method == "gradcam" else "EigenCAM"
            suffix = " (Improved CNN)" if use_ensemble else ""
            st.image(overlay, caption=f"Model focus ({cam_name}{suffix})", use_container_width=True)
        elif cam_error:
            st.warning(f"Could not generate heatmap: {cam_error}")
        else:
            st.info("Enable Show heatmap in the sidebar to see where the model focused.")

    if show_tips and overlay is not None:
        st.caption("Warm red/yellow areas had the strongest influence on the decision; blue areas were ignored.")

    st.markdown("##### Probabilities")
    bars = "".join([
        prob_bar("Fire", res["fire_prob"], FIRE),
        prob_bar("No fire", res["nofire_prob"], SAFE),
    ])
    st.markdown(bars, unsafe_allow_html=True)

    # Compare all 5 models
    st.markdown("---")
    cmp_l, cmp_r = st.columns([3.5, 1.5], vertical_alignment="center")
    with cmp_l:
        st.markdown("##### Compare all 5 models on this image")
        st.caption("See how the two custom CNNs compare against the three pretrained ImageNet models.")
    with cmp_r:
        run_compare = st.button("Compare all 5 models", use_container_width=True)

    if run_compare:
        image.save(temp_path)
        rows = []
        verdicts = set()
        with st.spinner("Running all 5 models..."):
            for k, m_info in MODELS.items():
                ckpt = find_checkpoint(m_info["ckpt"])
                if ckpt is None:
                    rows.append({
                        "Group": m_info["origin_text"],
                        "Model": model_label(k),
                        "Verdict": "Checkpoint unavailable",
                        "Fire probability": "-",
                    })
                    continue
                try:
                    m_obj = load_cached_model(ckpt, m_info["arch"], str(device))
                    _, _, probs = predict_image(m_obj, str(temp_path), device)
                    _, v_title, _ = classify_with_threshold(probs["fire"], threshold)
                    verdicts.add("fire" if probs["fire"] >= threshold else "nofire")
                    rows.append({
                        "Group": m_info["origin_text"],
                        "Model": model_label(k),
                        "Verdict": v_title,
                        "Fire probability": f"{probs['fire']:.1%}",
                    })
                except Exception as exc:
                    rows.append({
                        "Group": m_info["origin_text"],
                        "Model": model_label(k),
                        "Verdict": f"Error: {exc}",
                        "Fire probability": "-",
                    })

        if len(verdicts) == 1:
            only = "Fire" if next(iter(verdicts)) == "fire" else "No fire"
            st.success(f"All 5 models agree at threshold {threshold:.0%}: **{only}**.")
        elif len(verdicts) > 1:
            st.info("Models disagree on this image — compare the rows below.")

        st.dataframe(rows, use_container_width=True, hide_index=True)

    if temp_path.exists():
        temp_path.unlink()

    with st.expander("Technical details"):
        info = MODELS[model_key]
        st.markdown(
            f"- **Active mode**: {res['model_used']} ({res['origin_used']})\n"
            f"- **Alert threshold**: {threshold:.2f}\n"
            f"- **Selected model architecture**: {info['arch_summary']}\n"
            f"- **Input**: {image.size[0]} x {image.size[1]} px (resized to 224 x 224, evaluated with horizontal-flip TTA on `{device}`)"
        )


def render_batch_detect(model_key, checkpoint_path, use_ensemble, threshold, device):
    files = st.file_uploader(
        "Upload multiple forest or landscape photos",
        type=["jpg", "jpeg", "png", "bmp"],
        accept_multiple_files=True,
    )
    if not files:
        st.caption("Select two or more images to score them in a batch and export a CSV report.")
        return

    rows = []
    flagged = []
    temp_path = Path(__file__).parent / "temp_batch.jpg"

    progress = st.progress(0.0, text="Scoring batch...")
    for idx, f in enumerate(files):
        img = Image.open(f).convert("RGB")
        img.save(temp_path)
        res = run_inference_on_path(
            str(temp_path), model_key, checkpoint_path, use_ensemble, threshold, device
        )
        rows.append({
            "File": f.name,
            "Verdict": res["title"],
            "Fire probability": round(res["fire_prob"], 4),
            "Status": res["status"],
        })
        if res["status"] in ("fire", "review"):
            flagged.append((f.name, res["title"], res["fire_prob"], img))
        progress.progress((idx + 1) / len(files), text=f"Scored {idx + 1} of {len(files)} images")
    progress.empty()
    if temp_path.exists():
        temp_path.unlink()

    n_fire = sum(1 for r in rows if r["Status"] == "fire")
    n_review = sum(1 for r in rows if r["Status"] == "review")
    n_safe = sum(1 for r in rows if r["Status"] == "safe")

    cards = "".join([
        metric_box("Fire detected", str(n_fire), f"at {threshold:.0%} threshold"),
        metric_box("Needs review", str(n_review), "borderline or disagreement"),
        metric_box("No fire", str(n_safe), f"out of {len(rows)} total"),
    ])
    st.markdown(f'<div class="metric-grid-3">{cards}</div>', unsafe_allow_html=True)

    display_rows = sorted(rows, key=lambda r: r["Fire probability"], reverse=True)
    st.dataframe(
        [
            {
                "File": r["File"],
                "Verdict": r["Verdict"],
                "Fire probability": f"{r['Fire probability']:.1%}",
            }
            for r in display_rows
        ],
        use_container_width=True,
        hide_index=True,
    )

    buf = io.StringIO()
    writer = csv.DictWriter(buf, fieldnames=["File", "Verdict", "Fire probability", "Status"])
    writer.writeheader()
    writer.writerows(display_rows)
    st.download_button(
        "Download CSV report",
        data=buf.getvalue(),
        file_name="fire_detection_batch.csv",
        mime="text/csv",
    )

    if flagged:
        st.markdown("##### Flagged images (Fire or Needs review)")
        flagged.sort(key=lambda item: item[2], reverse=True)
        cols = st.columns(3, gap="medium")
        for idx, (fname, title, prob, img) in enumerate(flagged[:9]):
            with cols[idx % 3]:
                st.image(img, caption=f"{fname} — {title} ({prob:.1%})", use_container_width=True)


def render_video_detect(model_key, checkpoint_path, use_ensemble, threshold,
                        show_gradcam, gradcam_method, device):
    video_file = st.file_uploader(
        "Upload a short video clip (MP4, MOV, AVI)",
        type=["mp4", "mov", "avi", "mkv"],
    )
    sample_sec = st.slider(
        "Sample 1 frame every (seconds)",
        min_value=0.5, max_value=5.0, value=1.0, step=0.5,
    )

    if video_file is None:
        st.caption("Upload a short clip to track fire probability over time and inspect the peak-risk frame.")
        return

    try:
        import cv2
    except ImportError:
        st.error("OpenCV (`cv2`) is required for video inference.")
        return

    suffix = Path(video_file.name).suffix or ".mp4"
    with tempfile.NamedTemporaryFile(delete=False, suffix=suffix) as tmp_vid:
        tmp_vid.write(video_file.read())
        vid_path = Path(tmp_vid.name)

    cap = cv2.VideoCapture(str(vid_path))
    fps = cap.get(cv2.CAP_PROP_FPS) or 25.0
    total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT) or 0)
    step_frames = max(1, int(round(fps * sample_sec)))
    max_samples = 60

    timestamps = []
    fire_probs = []
    peak = None
    temp_frame = Path(__file__).parent / "temp_video_frame.jpg"

    frame_idx = 0
    sampled = 0
    with st.spinner("Sampling and analyzing video frames..."):
        while cap.isOpened() and sampled < max_samples:
            cap.set(cv2.CAP_PROP_POS_FRAMES, frame_idx)
            ok, frame_bgr = cap.read()
            if not ok:
                break
            frame_rgb = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2RGB)
            pil_img = Image.fromarray(frame_rgb)
            pil_img.save(temp_frame)
            res = run_inference_on_path(
                str(temp_frame), model_key, checkpoint_path, use_ensemble, threshold, device
            )
            t_sec = round(frame_idx / fps, 1)
            timestamps.append(t_sec)
            fire_probs.append(res["fire_prob"])
            if peak is None or res["fire_prob"] > peak["fire_prob"]:
                peak = {
                    "time": t_sec,
                    "fire_prob": res["fire_prob"],
                    "title": res["title"],
                    "status": res["status"],
                    "image": pil_img,
                    "cam_model": res["cam_model"],
                    "cam_arch": res["cam_arch"],
                }
            sampled += 1
            frame_idx += step_frames
            if total_frames and frame_idx >= total_frames:
                break

    cap.release()
    if vid_path.exists():
        vid_path.unlink()

    if not fire_probs:
        st.warning("Could not read any frames from this video.")
        if temp_frame.exists():
            temp_frame.unlink()
        return

    flagged_count = sum(1 for p in fire_probs if p >= threshold)
    cards = "".join([
        metric_box("Frames sampled", str(len(fire_probs)), f"every {sample_sec:.1f}s"),
        metric_box("Frames above threshold", str(flagged_count), f"threshold {threshold:.0%}"),
        metric_box("Peak fire score", f"{peak['fire_prob']:.1%}", f"at {peak['time']:.1f}s"),
    ])
    st.markdown(f'<div class="metric-grid-3">{cards}</div>', unsafe_allow_html=True)

    st.markdown("##### Fire probability over time")
    chart_data = {"Time (s)": timestamps, "Fire probability": fire_probs}
    st.line_chart(chart_data, x="Time (s)", y="Fire probability", use_container_width=True)

    st.markdown(f"##### Peak-risk frame ({peak['time']:.1f}s — {peak['title']} at {peak['fire_prob']:.1%})")
    overlay = None
    if show_gradcam:
        try:
            peak["image"].save(temp_frame)
            _, _, overlay, _ = generate_gradcam(
                peak["cam_model"], str(temp_frame), peak["cam_arch"], device, gradcam_method
            )
        except Exception:
            overlay = None

    if temp_frame.exists():
        temp_frame.unlink()

    c1, c2 = st.columns(2, gap="medium")
    with c1:
        st.image(peak["image"], caption=f"Frame at {peak['time']:.1f}s", use_container_width=True)
    with c2:
        if overlay is not None:
            st.image(overlay, caption=f"Model focus ({gradcam_method})", use_container_width=True)
        else:
            st.info("Enable Show heatmap in the sidebar to inspect model focus on the peak frame.")


def render_detect(model_key, checkpoint_path, use_ensemble, threshold,
                  show_gradcam, gradcam_method, device, show_tips):
    if not use_ensemble and checkpoint_path is None:
        st.warning(
            f"No checkpoint found for **{model_label(model_key)}**. "
            "Train one with `python src/train.py` or choose another model in the sidebar."
        )
        return

    mode = st.radio(
        "Input mode",
        ["Single image", "Batch images", "Video clip"],
        index=0,
        horizontal=True,
        label_visibility="collapsed",
    )

    if mode == "Single image":
        render_single_detect(
            model_key, checkpoint_path, use_ensemble, threshold,
            show_gradcam, gradcam_method, device, show_tips,
        )
    elif mode == "Batch images":
        render_batch_detect(model_key, checkpoint_path, use_ensemble, threshold, device)
    else:
        render_video_detect(
            model_key, checkpoint_path, use_ensemble, threshold,
            show_gradcam, gradcam_method, device,
        )


# ---------------------------------------------------------------------------
# Tab 2: Models (Custom vs Pretrained + Speed/Size Benchmark)
# ---------------------------------------------------------------------------

def render_model_group_list(keys, metrics_map):
    blocks = []
    for key in keys:
        m = MODELS[key]
        met = metrics_map.get(key)
        score = (
            f"{met['accuracy']:.2%} accuracy &middot; {met['per_class']['fire']['recall']:.1%} fire recall"
            if met else "Not evaluated yet"
        )
        blocks.append(
            f'<div class="model-row">'
            f'<div class="model-row-head">'
            f'<span class="model-row-name">{model_label(key)}</span>'
            f'<span class="model-row-score">{score}</span>'
            f'</div>'
            f'<div class="model-row-desc">{m["blurb"]}</div>'
            f'<div class="model-row-meta">{m["arch_summary"]} &middot; '
            f'{m["trainable_params"]} / {m["total_params"]} trainable ({m["trainable_pct"]})</div>'
            f'</div>'
        )
    st.markdown("".join(blocks), unsafe_allow_html=True)


def render_models():
    all_metrics = load_all_metrics()

    col1, col2 = st.columns(2, gap="large")
    with col1:
        st.markdown("#### Built from scratch")
        st.caption(
            "Designed layer-by-layer in `src/model.py` and trained from random weights "
            "solely on the 1,329 DeepFire training images."
        )
        render_model_group_list(["improved", "baseline"], all_metrics)

    with col2:
        st.markdown("#### Pretrained on ImageNet")
        st.caption(
            "Existing `torchvision` architectures pretrained on 1.2M ImageNet images, "
            "adapted to fire detection via transfer learning."
        )
        render_model_group_list(["resnet18_finetuned", "mobilenetv2", "resnet18"], all_metrics)

    st.markdown("---")
    st.markdown("#### Speed, size, and accuracy")
    bench = load_json_result("benchmark.json")
    bench_models = bench.get("models", {}) if bench else {}
    gpu_note = f" (GPU: {bench['gpu_name']})" if bench and bench.get("gpu_name") else ""

    rows = []
    for key, m in MODELS.items():
        met = all_metrics.get(key)
        b = bench_models.get(m["ckpt"], {})
        row = {
            "Model": model_label(key),
            "Origin": m["origin_text"],
            "Params": m["total_params"],
            "Accuracy": f"{met['accuracy']:.2%}" if met else "N/A",
            "Fire recall": f"{met['per_class']['fire']['recall']:.1%}" if met else "N/A",
        }
        if b:
            row["CPU latency"] = f"{b['cpu_median_ms']:.1f} ms"
            if b.get("gpu_median_ms") is not None:
                row["GPU latency"] = f"{b['gpu_median_ms']:.1f} ms"
            row["Checkpoint"] = f"{b['checkpoint_mb']:.1f} MB"
        rows.append(row)

    st.dataframe(rows, use_container_width=True, hide_index=True)
    if bench_models:
        st.caption(
            f"Single-image median latency measured with horizontal-flip TTA{gpu_note}. "
            "MobileNetV2 and Baseline CNN offer the fastest CPU inference; Improved CNN and "
            "fine-tuned ResNet18 achieve the highest accuracy and fire recall."
        )

    onnx_bench = load_json_result("onnx_benchmark.json")
    if onnx_bench and onnx_bench.get("models"):
        st.markdown("---")
        st.markdown("#### Edge deployment: ONNX & INT8 quantization")
        st.caption(
            "Single-pass CPU inference latency, model size, and test-set accuracy parity "
            "(without TTA) across PyTorch FP32, ONNX Runtime FP32, and dynamically quantized INT8."
        )
        o_rows = []
        for ckpt_key, om in onnx_bench["models"].items():
            o_rows.append({
                "Model": CKPT_TO_DISPLAY.get(ckpt_key, ckpt_key),
                "PyTorch CPU": f"{om['pytorch_cpu_ms']:.1f} ms",
                "ONNX FP32": f"{om['onnx_fp32_cpu_ms']:.1f} ms ({om['onnx_fp32_mb']:.1f} MB)",
                "ONNX INT8": f"{om['onnx_int8_cpu_ms']:.1f} ms ({om['onnx_int8_mb']:.1f} MB)",
                "FP32 acc": f"{om['onnx_fp32_acc']:.2%}",
                "INT8 acc": f"{om['onnx_int8_acc']:.2%}",
            })
        st.dataframe(o_rows, use_container_width=True, hide_index=True)


# ---------------------------------------------------------------------------
# Tab 3: Performance (Metrics, Calibration, OOD Lighting Stress Test)
# ---------------------------------------------------------------------------

def render_performance(model_key):
    info = MODELS[model_key]
    metrics = load_metrics(info["ckpt"])
    calib = load_json_result("calibration_metrics.json")
    model_calib = calib.get("models", {}).get(info["ckpt"]) if calib else None

    st.markdown(f"#### {model_label(model_key)}")
    st.caption(f"{info['origin_text']} — {info['blurb']}")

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

        cards = "".join([
            metric_box("Test accuracy", f"{acc:.2%}" if acc else "N/A",
                       f"95% CI {ci[0]:.1%} to {ci[1]:.1%}" if ci[0] else ""),
            metric_box("ROC-AUC", f"{auc:.4f}" if auc else "N/A", f"n = {n} test images"),
            metric_box("Fire recall", f"{fire.get('recall', 0):.1%}" if fire else "N/A",
                       "real fires caught"),
            metric_box("Fire precision", f"{fire.get('precision', 0):.1%}" if fire else "N/A",
                       f"ECE {model_calib['ece']:.4f}" if model_calib else "fire calls correct"),
        ])
        st.markdown(f'<div class="metric-grid">{cards}</div>', unsafe_allow_html=True)
        st.caption(
            f"With {n} test images, accuracy differences of 1–2 points are within sampling noise. "
            "Check the 95% confidence interval alongside the point estimate."
        )

    st.markdown("")
    diag_cm, diag_roc, diag_curves = st.tabs(
        ["Confusion matrix", "ROC curve", "Training curves"]
    )
    with diag_cm:
        show_image_if_exists(RESULTS_DIR / f"{info['ckpt']}_confusion_matrix.png",
                             "Confusion matrix on test set")
    with diag_roc:
        show_image_if_exists(RESULTS_DIR / f"{info['ckpt']}_roc_curve.png",
                             "ROC curve on test set")
    with diag_curves:
        show_image_if_exists(RESULTS_DIR / f"{info['ckpt']}_curves.png",
                             "Training and validation loss/accuracy")

    misclassified_path = RESULTS_DIR / f"{info['ckpt']}_misclassified.png"
    if misclassified_path.exists():
        with st.expander(f"Misclassified test images ({model_label(model_key)})"):
            st.image(str(misclassified_path), use_container_width=True)

    st.markdown("---")
    st.markdown("#### All models compared")

    all_metrics = load_all_metrics()
    rows = []
    for key, m in all_metrics.items():
        if m is None:
            continue
        meta = MODELS[key]
        ci = m.get("accuracy_ci95", [0, 0])
        mc = calib.get("models", {}).get(meta["ckpt"]) if calib else None
        row = {
            "Model": model_label(key),
            "Origin": meta["origin_text"],
            "Accuracy": f"{m['accuracy']:.2%}",
            "95% CI": f"{ci[0]:.1%} to {ci[1]:.1%}",
            "ROC-AUC": f"{m['roc_auc']:.4f}",
            "Fire recall": f"{m['per_class']['fire']['recall']:.1%}",
        }
        if mc:
            row["ECE"] = f"{mc['ece']:.4f}"
        rows.append(row)
    if rows:
        st.dataframe(rows, use_container_width=True, hide_index=True)

    show_image_if_exists(RESULTS_DIR / "model_comparison.png", "Model comparison")

    # OOD Lighting Stress Test
    stress = load_json_result("stress_test.json")
    if stress and stress.get("models"):
        st.markdown("---")
        st.markdown("#### Lighting & false-alarm stress test")
        st.caption(
            f"False alarm rate (% of {stress.get('n_nofire', '?')} unseen no-fire test images "
            "wrongly flagged as fire at 0.50 threshold) under synthetic sunlight glare, strong "
            "golden sunset color shifts, and fog/haze. Lower is better."
        )
        s_rows = []
        for ckpt_key, scores in stress["models"].items():
            s_rows.append({
                "Model": CKPT_TO_DISPLAY.get(ckpt_key, ckpt_key),
                "Clean no-fire": f"{scores['clean_nofire']['false_alarm_rate']:.1%}",
                "Intense sunlight glare": f"{scores['intense_sunlight_glare']['false_alarm_rate']:.1%}",
                "Golden sunset cast": f"{scores['golden_sunset_cast']['false_alarm_rate']:.1%}",
                "Fog / haze": f"{scores['fog_haze']['false_alarm_rate']:.1%}",
            })
        st.dataframe(s_rows, use_container_width=True, hide_index=True)
        st.caption(
            "Symmetric sun-glare and white-balance augmentation train the custom CNNs to resist "
            "both localized sunspots and global warm golden-hour color casts."
        )

    # Zero-shot External OOD Dataset Evaluation
    ood = load_json_result("ood_external_metrics.json")
    if ood and ood.get("models"):
        st.markdown("---")
        st.markdown("#### Zero-shot external OOD benchmark")
        st.caption(
            f"Evaluated zero-shot (no fine-tuning) on {ood.get('dataset_name', 'an external dataset')} "
            f"(n = {ood.get('n_total', '?')}: {ood.get('n_fire', '?')} fire, {ood.get('n_nofire', '?')} no-fire) "
            "with perceptual-hash deduplication against DeepFire."
        )
        ood_rows = []
        for ckpt_key, st_m in ood["models"].items():
            ci = st_m.get("accuracy_ci95", [0, 0])
            ood_rows.append({
                "Model": CKPT_TO_DISPLAY.get(ckpt_key, ckpt_key),
                "OOD Accuracy": f"{st_m['accuracy']:.2%}",
                "95% CI": f"{ci[0]:.1%} to {ci[1]:.1%}",
                "ROC-AUC": f"{st_m['roc_auc']:.4f}" if st_m.get("roc_auc") is not None else "N/A",
                "Fire recall": f"{st_m['fire_recall']:.1%}",
                "No-fire specificity": f"{st_m['nofire_specificity']:.1%}",
            })
        st.dataframe(ood_rows, use_container_width=True, hide_index=True)


# ---------------------------------------------------------------------------
# Tab 4: Heatmaps / Interpretability
# ---------------------------------------------------------------------------

def render_interpretability():
    st.markdown("#### How the models look at images")
    st.markdown(
        "**Grad-CAM** weights the final convolutional layer's activations by their gradients "
        "to show which regions drove the prediction. **EigenCAM** uses the principal component "
        "of those activations and often yields sharper outlines.\n\n"
        "Across the test set, the heatmaps show the models focus on flames and smoke plumes "
        "rather than background artifacts—and reveal what causes mistakes in failure cases."
    )

    galleries = [
        ("gradcam_true_positives.png", "True positives"),
        ("gradcam_true_negatives.png", "True negatives"),
        ("gradcam_false_positives.png", "False positives"),
        ("gradcam_false_negatives.png", "False negatives"),
    ]
    available = [(f, c) for f, c in galleries if (RESULTS_DIR / f).exists()]
    if available:
        tabs = st.tabs([c for _, c in available])
        for tab, (fname, caption) in zip(tabs, available):
            with tab:
                st.image(str(RESULTS_DIR / fname), caption=caption, use_container_width=True)
    else:
        st.caption("Grad-CAM galleries not found in `results/`.")

    st.markdown("---")
    st.markdown("#### Hard cases")
    hard = load_metrics("hard_cases")
    if hard:
        ci = hard.get("accuracy_ci95", [0, 0])
        cards = "".join([
            metric_box("Hard-case accuracy", f"{hard['accuracy']:.0%}",
                       f"95% CI {ci[0]:.0%} to {ci[1]:.0%}, n = {hard['n']}"),
            metric_box("Fire recall", f"{hard['fire_recall']:.0%}", "on mined hard cases"),
            metric_box("No-fire specificity", f"{hard['nofire_specificity']:.0%}",
                       "red foliage is the main trap"),
        ])
        st.markdown(f'<div class="metric-grid-3">{cards}</div>', unsafe_allow_html=True)
        st.caption(
            "Hard cases are mined by running all checkpoints over the splits and keeping errors, "
            "disagreements, or low-margin predictions. Red autumn foliage and twilight skies remain "
            "the hardest false-alarm cases."
        )
    show_image_if_exists(RESULTS_DIR / "hard_cases_failures.png", "Hard-case failures")


# ---------------------------------------------------------------------------
# Tab 5: About
# ---------------------------------------------------------------------------

def render_about():
    col1, col2 = st.columns([3, 2], gap="large")
    with col1:
        st.markdown("#### Methodology")
        st.markdown(
            "- **Dataset**: [DeepFire](https://www.kaggle.com/datasets/alik05/forest-fire-dataset) — "
            "1,900 balanced images (950 fire / 950 no-fire), split 70/15/15 with full-frame resize, "
            "sun-glare augmentation, color jitter, and random erasing.\n"
            "- **Custom CNNs**: 4-stage Residual + SE `BaselineCNN` (2.03M params) and multi-scale "
            "Residual + CBAM `ImprovedCNN` (7.93M params) with dual pooling, trained from scratch "
            "with MixUp/CutMix and cosine LR decay.\n"
            "- **Pretrained models**: ImageNet `ResNet18` and `MobileNetV2` as frozen feature "
            "extractors, plus a stage-2 fine-tuned `ResNet18` unfreezing `layer3` and `layer4`.\n"
            "- **Evaluation**: Accuracy with 95% Wilson CI, ROC-AUC, ECE calibration, latency "
            "benchmarks, lighting stress tests, and mined hard cases.\n"
            "- **Interpretability**: Grad-CAM and EigenCAM overlays."
        )
    with col2:
        st.markdown("#### Limitations")
        st.warning(
            "**Educational project, not for production use.**\n\n"
            "- Trained on a single curated dataset; real-world scenes vary far more.\n"
            "- Red autumn foliage and twilight skies can still resemble fire.\n"
            "- A deployed system would need smoke-only detection, video context, and "
            "geographically diverse data."
        )
        st.markdown("#### Stack")
        st.markdown("PyTorch, torchvision, OpenCV, pytorch-grad-cam, and Streamlit.")


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

def main():
    inject_css()

    if "tour_seen" not in st.session_state:
        st.session_state.tour_seen = False
        st.session_state.tour_step = 0
        st.session_state.open_tour = True

    calib_data = load_json_result("calibration_metrics.json")

    # --- Sidebar ---
    with st.sidebar:
        st.markdown("### Model")

        use_ensemble = st.checkbox(
            "Ensemble mode (Improved CNN + ResNet18)",
            value=False,
            help="Averages your best custom CNN and best pretrained model, flagging disagreements as Needs review.",
        )

        group_ids = [g[0] for g in MODEL_GROUPS]
        group_labels = dict(MODEL_GROUPS)
        selected_group = st.radio(
            "Group",
            group_ids,
            index=0,
            format_func=lambda g: group_labels[g],
            disabled=use_ensemble,
        )

        filtered_keys = [
            k for k, v in MODELS.items()
            if selected_group == "all" or v["origin"] == selected_group
        ]

        model_key = st.selectbox(
            "Active model",
            filtered_keys,
            index=0,
            format_func=model_label,
            disabled=use_ensemble,
        )

        info = MODELS[model_key]
        metrics = load_metrics(info["ckpt"])
        if use_ensemble:
            st.caption("Custom + Pretrained · flags model disagreements")
        else:
            acc_str = f" · {metrics['accuracy']:.1%} test acc" if metrics else ""
            st.caption(f"{info['origin_text']} · {info['total_params']} params{acc_str}")

        checkpoint_path = find_checkpoint(info["ckpt"])
        with st.expander("Model specs"):
            st.markdown(
                f"**Architecture:** {info['arch_summary']}\n\n"
                f"**Training:** {info['training_scope']}\n\n"
                f"**Parameters:** {info['trainable_params']} trainable / {info['total_params']} total ({info['trainable_pct']})\n\n"
                f"**Checkpoint:** `{Path(checkpoint_path).name if checkpoint_path else 'Missing'}`"
            )

        st.markdown("---")
        threshold = st.slider(
            "Alert threshold",
            min_value=0.10, max_value=0.90, value=0.50, step=0.05,
            help="Lower catches more fires; higher reduces false alarms on sunsets or red foliage.",
        )
        if calib_data:
            calib_key = "ensemble_custom_pretrained" if use_ensemble else info["ckpt"]
            entry = calib_data.get("models", {}).get(calib_key)
            if entry:
                match_t = min(entry["thresholds"], key=lambda r: abs(r["threshold"] - threshold))
                st.caption(
                    f"Test set at {threshold:.2f}: {match_t['fire_recall']:.1%} recall · "
                    f"{match_t['fire_precision']:.1%} precision "
                    f"({match_t['false_positives']} FP, {match_t['false_negatives']} FN)"
                )

        st.markdown("---")
        show_gradcam = st.checkbox("Show heatmap", value=True)
        gradcam_method = "gradcam"
        if show_gradcam:
            gradcam_method = st.radio(
                "Heatmap method",
                ["gradcam", "eigencam"],
                index=0,
                horizontal=True,
                format_func=lambda m: "Grad-CAM" if m == "gradcam" else "EigenCAM",
            )

        st.markdown("---")
        show_tips = st.checkbox("Show beginner tips", value=True)
        if st.button("Quick tour", use_container_width=True):
            st.session_state.tour_step = 0
            st.session_state.open_tour = True
            st.rerun()

    # --- Header ---
    st.markdown(
        '<h1 class="header-title">Forest Fire Detection</h1>'
        '<p class="header-sub">Check a forest photo, batch, or video clip for fire and inspect where the model looks.</p>',
        unsafe_allow_html=True,
    )

    if st.session_state.get("open_tour", False):
        show_tutorial_dialog()

    # --- Tabs ---
    tab_detect, tab_models, tab_perf, tab_interp, tab_about = st.tabs(
        ["Detect", "Models", "Performance", "Heatmaps", "About"]
    )

    with tab_detect:
        render_detect(
            model_key, checkpoint_path, use_ensemble, threshold,
            show_gradcam, gradcam_method, get_device(), show_tips,
        )
    with tab_models:
        render_models()
    with tab_perf:
        render_performance(model_key)
    with tab_interp:
        render_interpretability()
    with tab_about:
        render_about()

    st.markdown(
        '<div class="footnote">'
        'Trained on the <a href="https://www.kaggle.com/datasets/alik05/forest-fire-dataset" '
        'target="_blank">DeepFire dataset</a> (1,900 images). '
        '<a href="https://github.com/VaradHajare/Forest-Fire-Detection-using-Deep-Learning" '
        'target="_blank">Source on GitHub</a>. '
        'Educational project, not a production fire-detection system.'
        '</div>',
        unsafe_allow_html=True,
    )


if __name__ == "__main__":
    main()
