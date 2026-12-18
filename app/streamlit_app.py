"""
Streamlit web application for Forest Fire Detection.

Upload a forest/landscape image and get a prediction (fire or no-fire)
with confidence score and optional Grad-CAM visualization.

Run with: streamlit run app/streamlit_app.py
"""

import sys
from pathlib import Path

# Add src/ to Python path so we can import our modules
sys.path.insert(0, str(Path(__file__).parent.parent / "src"))

import streamlit as st
import torch
import numpy as np
from PIL import Image

from predict import load_model, predict_image, CLASS_NAMES
from gradcam import generate_gradcam


# Page configuration
st.set_page_config(
    page_title="Forest Fire Detection",
    page_icon="\U0001f525",
    layout="centered",
    initial_sidebar_state="expanded",
)


@st.cache_resource
def load_cached_model(checkpoint_path, model_name, device_str):
    """Cache the model so it is not reloaded on every interaction."""
    device = torch.device(device_str)
    return load_model(checkpoint_path, model_name, device=device)


def get_device():
    """Get the best available device."""
    return torch.device("cuda" if torch.cuda.is_available() else "cpu")


def main():
    # Custom CSS for better styling
    st.markdown("""
    <style>
    .main-header {
        text-align: center;
        padding: 1rem 0;
    }
    .prediction-fire {
        background-color: #ffebee;
        border-left: 5px solid #f44336;
        padding: 1rem;
        border-radius: 4px;
    }
    .prediction-safe {
        background-color: #e8f5e9;
        border-left: 5px solid #4caf50;
        padding: 1rem;
        border-radius: 4px;
    }
    </style>
    """, unsafe_allow_html=True)

    # Header
    st.title("\U0001f525 Forest Fire Detection")
    st.markdown(
        "Upload a forest or landscape image to detect whether it contains fire. "
        "Powered by ImageNet-pretrained CNNs (transfer learning) on the DeepFire dataset."
    )

    # Sidebar configuration
    st.sidebar.header("Settings")

    # Each UI option maps to a backbone architecture (for load_model / Grad-CAM),
    # a checkpoint filename stem, a dropdown label, and a one-line blurb.
    MODELS = {
        "mobilenetv2": {
            "arch": "mobilenetv2", "ckpt": "mobilenetv2_frozen",
            "label": "MobileNetV2 (Frozen | 99.0%)",
            "blurb": "Lightweight pretrained backbone used as a frozen feature extractor.",
        },
        "resnet18_finetuned": {
            "arch": "resnet18", "ckpt": "resnet18_finetuned",
            "label": "ResNet18 (Fine-tuned | 98.6%)",
            "blurb": "Pretrained ResNet18 with its last block fine-tuned on fire images.",
        },
        "resnet18": {
            "arch": "resnet18", "ckpt": "resnet18_frozen",
            "label": "ResNet18 (Frozen | 97.2%)",
            "blurb": "Deep pretrained backbone used as a frozen feature extractor.",
        },
        "improved": {
            "arch": "improved", "ckpt": "improved_cnn",
            "label": "Improved CNN (From Scratch | 95.8%)",
            "blurb": "Deeper 5-block CNN with batch normalization, trained entirely from scratch.",
        },
        "baseline": {
            "arch": "baseline", "ckpt": "baseline_cnn",
            "label": "Baseline CNN (From Scratch | 94.8%)",
            "blurb": "Simple 3-block CNN trained entirely from scratch.",
        },
    }

    model_key = st.sidebar.selectbox(
        "Model",
        list(MODELS.keys()),
        index=0,
        format_func=lambda k: MODELS[k]["label"],
    )
    arch = MODELS[model_key]["arch"]
    st.sidebar.caption(MODELS[model_key]["blurb"])

    models_dir = Path(__file__).parent.parent / "models"
    checkpoints = sorted(models_dir.glob("*.pth")) if models_dir.exists() else []

    if not checkpoints:
        st.error(
            "No model checkpoints found in the models/ directory. "
            "Please train a model first using `python src/train.py`."
        )
        return

    ckpt_stem = MODELS[model_key]["ckpt"]
    matching_checkpoints = [cp for cp in checkpoints if ckpt_stem in cp.name.lower()]

    if not matching_checkpoints:
        st.sidebar.error(f"No checkpoint found for {MODELS[model_key]['label']}!")
        return

    checkpoint_path = str(matching_checkpoints[0])

    show_gradcam = st.sidebar.checkbox("Show Grad-CAM Visualization", value=True)
    gradcam_method = st.sidebar.selectbox(
        "Grad-CAM Method",
        ["gradcam", "eigencam"],
        index=0,
        help="GradCAM is standard; EigenCAM often produces cleaner visualizations"
    )

    # Load model
    device = get_device()
    st.sidebar.info(f"Device: {device}")

    try:
        model = load_cached_model(checkpoint_path, arch, str(device))
    except Exception as e:
        st.error(f"Error loading model: {e}")
        return

    # File upload
    uploaded_file = st.file_uploader(
        "Choose an image",
        type=["jpg", "jpeg", "png", "bmp"],
        help="Upload a forest or landscape image"
    )

    if uploaded_file is not None:
        # Display the uploaded image
        image = Image.open(uploaded_file).convert("RGB")

        col1, col2 = st.columns(2)

        with col1:
            st.image(image, caption="Uploaded Image", use_container_width=True)

        # Make prediction
        with st.spinner("Analyzing image..."):
            # Save temp file for prediction functions
            temp_path = Path(__file__).parent / "temp_upload.jpg"
            image.save(temp_path)

            class_name, confidence, probabilities = predict_image(model, str(temp_path), device)

            # Grad-CAM
            overlay = None
            if show_gradcam:
                try:
                    rgb_img, heatmap, overlay, _ = generate_gradcam(
                        model, str(temp_path), arch, device, gradcam_method
                    )
                except Exception as e:
                    st.warning(f"Could not generate Grad-CAM: {e}")

            # Clean up temp file
            if temp_path.exists():
                temp_path.unlink()

        # Display Grad-CAM
        with col2:
            if overlay is not None:
                st.image(overlay, caption="Grad-CAM Visualization", use_container_width=True)
            else:
                st.info("Enable Grad-CAM in the sidebar to see model attention.")

        # Results section
        st.markdown("---")

        # Prediction result with colored indicator
        if class_name == "fire":
            st.error(f"\U0001f525 **FIRE DETECTED** (Confidence: {confidence:.1%})")
        else:
            st.success(f"\U0001f332 **No Fire Detected** (Confidence: {confidence:.1%})")

        # Probability breakdown
        st.markdown("#### Prediction Probabilities")
        for name, prob in probabilities.items():
            label = "\U0001f525 Fire" if name == "fire" else "\U0001f332 No Fire"
            st.progress(prob, text=f"{label}: {prob:.1%}")

        # Additional info
        with st.expander("About this prediction"):
            st.markdown(f"""
            - **Model**: {MODELS[model_key]["label"]}
            - **Checkpoint**: {Path(checkpoint_path).name}
            - **Device**: {device}
            - **Image size**: {image.size[0]} x {image.size[1]}
            - **Grad-CAM method**: {gradcam_method if show_gradcam else "disabled"}

            **Note**: This model was trained on the DeepFire dataset for educational
            purposes. It should not be used as a sole fire detection system in
            production environments.
            """)

    else:
        # Show instructions when no image is uploaded
        st.info(
            "\U0001f4f7 Upload an image above to get started. "
            "The model works best with outdoor forest or landscape images."
        )

    # Footer
    st.markdown("---")
    st.markdown(
        "*Transfer learning on the "
        "[DeepFire dataset](https://www.kaggle.com/datasets/alik05/forest-fire-dataset).*"
    )


if __name__ == "__main__":
    main()
