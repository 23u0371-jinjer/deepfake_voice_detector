
import streamlit as st
import numpy as np
import librosa
import joblib
import tensorflow as tf
import tempfile
import os
from pathlib import Path

# =====================================
# PAGE CONFIGURATION
# =====================================

st.set_page_config(
    page_title="Deepfake Audio Detection",
    page_icon="🎙️",
    layout="wide"
)

BASE_DIR = Path(__file__).resolve().parent

ML_MODEL_PATH = BASE_DIR / "best_model.pkl"
DL_MODEL_PATH = BASE_DIR / "Best_DL_Model.keras"
DL_PREPROCESS_PATH = BASE_DIR / "DL_preprocessing.npz"

# =====================================
# CUSTOM CSS
# =====================================

st.markdown("""
<style>
.stApp {
    background: linear-gradient(135deg, #10182d, #202d49);
    color: white;
}
h1, h2, h3, p, label {
    color: white !important;
}
.main-title {
    text-align: center;
    font-size: 40px;
    font-weight: bold;
    color: #75d6ff;
}
.subtitle {
    text-align: center;
    font-size: 18px;
    color: #d1e5ff;
}
.result-card {
    background: #263a58;
    padding: 25px;
    border-radius: 15px;
    text-align: center;
    margin-top: 20px;
}
</style>
""", unsafe_allow_html=True)

# =====================================
# LOAD TRAINED MODELS
# =====================================

@st.cache_resource
def load_ml_model():
    return joblib.load(ML_MODEL_PATH)

@st.cache_resource
def load_dl_model():
    return tf.keras.models.load_model(
        DL_MODEL_PATH,
        compile=False
    )

@st.cache_resource
def load_dl_preprocessing():
    data = np.load(DL_PREPROCESS_PATH)
    return data["mean"], data["std"]

# =====================================
# ML FEATURE EXTRACTION
# SAME AS YOUR ML TRAINING CODE
# =====================================

def extract_ml_features(file_path):

    audio, sr = librosa.load(
        file_path,
        sr=None
    )

    mfcc = librosa.feature.mfcc(
        y=audio,
        sr=sr,
        n_mfcc=13
    )

    return np.mean(mfcc.T, axis=0).reshape(1, -1)

# =====================================
# DL FEATURE EXTRACTION
# SAME AS YOUR DL TRAINING CODE
# =====================================

def extract_dl_features(file_path):

    sample_rate = 22050
    duration = 3
    n_mfcc = 40
    max_frames = 130

    audio, sr = librosa.load(
        file_path,
        sr=sample_rate,
        duration=duration
    )

    required_length = sample_rate * duration

    if len(audio) < required_length:
        audio = np.pad(
            audio,
            (0, required_length - len(audio))
        )
    else:
        audio = audio[:required_length]

    mfcc = librosa.feature.mfcc(
        y=audio,
        sr=sr,
        n_mfcc=n_mfcc,
        n_fft=2048,
        hop_length=512
    )

    if mfcc.shape[1] < max_frames:
        mfcc = np.pad(
            mfcc,
            ((0, 0), (0, max_frames - mfcc.shape[1]))
        )
    else:
        mfcc = mfcc[:, :max_frames]

    return mfcc.astype(np.float32)

# =====================================
# PREDICTION FUNCTIONS
# =====================================

def predict_ml(file_path):

    model = load_ml_model()

    features = extract_ml_features(file_path)

    prediction = int(model.predict(features)[0])

    probabilities = model.predict_proba(features)[0]

    human_index = list(model.classes_).index(0)
    ai_index = list(model.classes_).index(1)

    human_probability = probabilities[human_index] * 100
    ai_probability = probabilities[ai_index] * 100

    confidence = max(
        human_probability,
        ai_probability
    )

    return prediction, human_probability, ai_probability, confidence


def predict_dl(file_path):

    model = load_dl_model()

    mean, std = load_dl_preprocessing()

    features = extract_dl_features(file_path)

    # Use exact training normalization
    features = (features - mean[0]) / std[0]

    # CNN-LSTM input shape: (1, 130, 40)
    features = features.T[np.newaxis, ...]

    score = float(
        model.predict(features, verbose=0)[0][0]
    )

    ai_probability = score * 100
    human_probability = (1 - score) * 100

    prediction = 1 if score >= 0.5 else 0

    confidence = max(
        ai_probability,
        human_probability
    )

    return prediction, human_probability, ai_probability, confidence

# =====================================
# WEBSITE FRONTEND
# =====================================

st.markdown(
    '<div class="main-title">🎙️ DEEPFAKE AUDIO DETECTION</div>',
    unsafe_allow_html=True
)

st.markdown(
    '<div class="subtitle">AI vs Human Voice Detection Using Machine Learning and Deep Learning</div>',
    unsafe_allow_html=True
)

st.write("")

st.markdown("---")

st.subheader("🔍 Audio Detection")

st.write(
    "Upload an audio file to identify whether "
    "the voice is AI-generated or human."
)

model_choice = st.selectbox(
    "Select Detection Model",
    ["Machine Learning (Extra Trees)",
     "Deep Learning (CNN-LSTM)"]
)

uploaded_file = st.file_uploader(
    "Upload your audio file",
    type=["wav", "mp3", "ogg", "flac"]
)

if uploaded_file is not None:

    st.audio(uploaded_file)

    st.success("Audio uploaded successfully!")

    if st.button("🔍 Detect Audio", use_container_width=True):

        temp_path = None

        try:

            # Save uploaded audio temporarily
            suffix = Path(uploaded_file.name).suffix

            with tempfile.NamedTemporaryFile(
                delete=False,
                suffix=suffix
            ) as temp_file:

                temp_file.write(uploaded_file.getvalue())
                temp_path = temp_file.name

            with st.spinner("Analyzing audio... Please wait."):

                if model_choice.startswith("Machine"):

                    if not ML_MODEL_PATH.exists():
                        raise FileNotFoundError(
                            "best_model.pkl is missing."
                        )

                    result, human, ai, confidence = predict_ml(
                        temp_path
                    )

                    model_name = "Extra Trees"

                    accuracy = 97.20

                else:

                    if not DL_MODEL_PATH.exists():
                        raise FileNotFoundError(
                            "Best_DL_Model.keras is missing."
                        )

                    if not DL_PREPROCESS_PATH.exists():
                        raise FileNotFoundError(
                            "DL_preprocessing.npz is missing. "
                            "Save it from your DL training code first."
                        )

                    result, human, ai, confidence = predict_dl(
                        temp_path
                    )

                    model_name = "CNN-LSTM"

                    accuracy = 96.80

            # Display final result
            st.markdown("---")

            st.subheader("📊 Detection Result")

            if result == 1:

                st.error("🤖 AI-GENERATED VOICE")

            else:

                st.success("👤 HUMAN VOICE")

            col1, col2 = st.columns(2)

            with col1:
                st.metric(
                    "Confidence",
                    f"{confidence:.2f}%"
                )

            with col2:
                st.metric(
                    "Model Test Accuracy",
                    f"{accuracy:.2f}%"
                )

            st.write("### Voice Probability")

            st.write("Human Voice")
            st.progress(int(round(human)))

            st.write(f"{human:.2f}%")

            st.write("AI-Generated Voice")
            st.progress(int(round(ai)))

            st.write(f"{ai:.2f}%")

            st.info(f"Detection Model Used: {model_name}")

            st.caption(
                "Prediction is based on the trained dataset "
                "and may not be accurate for every unseen recording."
            )

        except Exception as e:

            st.error(f"Detection failed: {e}")

        finally:

            if temp_path and os.path.exists(temp_path):
                os.remove(temp_path)

# =====================================
# MODEL INFORMATION
# =====================================

st.markdown("---")

st.subheader("📈 Project Information")

col1, col2 = st.columns(2)

with col1:

    st.markdown("### Machine Learning")

    st.write("Best Model: Extra Trees")
    st.write("MFCC Features: 13")
    st.write("Test Accuracy: 97.20%")

with col2:

    st.markdown("### Deep Learning")

    st.write("Best Model: CNN-LSTM")
    st.write("MFCC Features: 40")
    st.write("Test Accuracy: 96.80%")

st.markdown("---")

st.markdown(
    "<center>Deepfake Audio Detection | Final Year Project</center>",
    unsafe_allow_html=True
)
