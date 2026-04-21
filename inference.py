"""
inference.py — Unified inference module for AI Detection Platform.

Provides image classification (PyTorch MobileNetV3) and text classification
(TF-IDF + Logistic Regression) with confidence scores and dynamic reasoning summaries.
"""

import os
import pickle
import torch
import torch.nn.functional as F
from torchvision import models, transforms
from PIL import Image
import numpy as np
import streamlit as st
from groq import Groq
from dotenv import load_dotenv

# ─── Groq Configuration ──────────────────────────────────────────────────
load_dotenv()
# Prioritize Streamlit secrets for deployment, fallback to direct key for local
GROQ_API_KEY = st.secrets.get("GROQ_API_KEY", os.getenv("GROQ_API_KEY"))
groq_client = Groq(api_key=GROQ_API_KEY)


# ─── Constants ──────────────────────────────────────────────────────────────
BASE_DIR = os.path.dirname(os.path.abspath(__file__))
IMAGE_MODEL_PATH = os.path.join(BASE_DIR, "models", "image_classifier.pth")
TEXT_MODEL_PATH = os.path.join(BASE_DIR, "models", "text_classifier.pkl")

IMAGE_CLASSES = ["Ai_generated_dataset", "real_dataset"]  # from ImageFolder order
IMAGE_LABELS = {0: "AI Generated", 1: "Real / Human"}
TEXT_LABELS = {0: "AI Generated", 1: "Human Written"}

DEVICE = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")

# ─── Image Transforms ──────────────────────────────────────────────────────
image_transforms = transforms.Compose([
    transforms.Resize((224, 224)),
    transforms.ToTensor(),
    transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225])
])


# ─── Model Loading (Cached) ────────────────────────────────────────────────
_image_model = None
_text_model = None


def load_image_model():
    """Load the trained PyTorch image classifier."""
    global _image_model
    if _image_model is not None:
        return _image_model

    checkpoint = torch.load(IMAGE_MODEL_PATH, map_location=DEVICE, weights_only=False)
    model = models.mobilenet_v3_small(weights=None)
    num_ftrs = model.classifier[3].in_features
    model.classifier[3] = torch.nn.Linear(num_ftrs, 2)
    model.load_state_dict(checkpoint['model_state_dict'])
    model = model.to(DEVICE)
    model.eval()
    _image_model = model
    return _image_model


def load_text_model():
    """Load the trained sklearn text classifier pipeline."""
    global _text_model
    if _text_model is not None:
        return _text_model

    with open(TEXT_MODEL_PATH, 'rb') as f:
        _text_model = pickle.load(f)
    return _text_model


# ─── Image Inference ────────────────────────────────────────────────────────
def classify_image(pil_image: Image.Image) -> dict:
    """
    Classify an uploaded PIL image as AI-generated or real.

    Returns:
        dict with keys: label, confidence, probabilities, summary
    """
    model = load_image_model()
    img_tensor = image_transforms(pil_image.convert("RGB")).unsqueeze(0).to(DEVICE)

    with torch.no_grad():
        outputs = model(img_tensor)
        probs = F.softmax(outputs, dim=1).cpu().numpy()[0]

    pred_idx = int(np.argmax(probs))
    confidence = float(probs[pred_idx])
    label = IMAGE_LABELS[pred_idx]

    summary = _generate_image_summary(label, confidence, probs)

    return {
        "label": label,
        "confidence": confidence,
        "probabilities": {
            "AI Generated": float(probs[0]),
            "Real / Human": float(probs[1])
        },
        "summary": summary
    }


# ─── Text Inference ────────────────────────────────────────────────────────
def classify_text(text: str) -> dict:
    """
    Classify input text as AI-generated or human-written.

    Returns:
        dict with keys: label, confidence, probabilities, summary, features
    """
    model = load_text_model()

    pred = model.predict([text])[0]
    proba = model.predict_proba([text])[0]

    confidence = float(max(proba))
    label = TEXT_LABELS[pred]

    # Extract linguistic features for reasoning
    features = _extract_text_features(text)
    summary = _generate_text_summary(label, confidence, proba, features)

    return {
        "label": label,
        "confidence": confidence,
        "probabilities": {
            "AI Generated": float(proba[0]),
            "Human Written": float(proba[1])
        },
        "features": features,
        "summary": summary
    }


# ─── Feature Extraction for Reasoning ──────────────────────────────────────
def _extract_text_features(text: str) -> dict:
    """Extract linguistic features used for generating the reasoning summary."""
    words = text.split()
    sentences = [s.strip() for s in text.replace('!', '.').replace('?', '.').split('.') if s.strip()]

    word_lengths = [len(w) for w in words]
    sentence_lengths = [len(s.split()) for s in sentences]

    # Vocabulary richness (type-token ratio)
    unique_words = set(w.lower() for w in words)
    ttr = len(unique_words) / max(len(words), 1)

    # Average word length
    avg_word_len = np.mean(word_lengths) if word_lengths else 0

    # Sentence length variance (AI tends to be more uniform)
    sent_len_std = float(np.std(sentence_lengths)) if len(sentence_lengths) > 1 else 0

    # Avg sentence length
    avg_sent_len = float(np.mean(sentence_lengths)) if sentence_lengths else 0

    # Repetition score: ratio of repeated bigrams
    bigrams = [f"{words[i]} {words[i+1]}" for i in range(len(words) - 1)]
    unique_bigrams = set(bigrams)
    bigram_repetition = 1 - (len(unique_bigrams) / max(len(bigrams), 1))

    return {
        "word_count": len(words),
        "sentence_count": len(sentences),
        "avg_word_length": round(avg_word_len, 2),
        "avg_sentence_length": round(avg_sent_len, 2),
        "sentence_length_std": round(sent_len_std, 2),
        "vocabulary_richness": round(ttr, 4),
        "bigram_repetition": round(bigram_repetition, 4),
    }


# ─── Dynamic Summary Generation ────────────────────────────────────────────
def _generate_image_summary(label: str, confidence: float, probs: np.ndarray) -> str:
    """Generate a dynamic reasoning summary for image classification using Groq API."""
    prompt = f"""
    You are an AI Forensic Expert. Analyze the following classification result from a deep learning model
    and provide a detailed, professional, and convincing reasoning summary for why this image might be AI generated or real.

    Classification Label: {label}
    Confidence: {confidence*100:.1f}%
    
    Model Probabilities:
    - AI Generated: {probs[0]*100:.1f}%
    - Real / Human: {probs[1]*100:.1f}%

    Focus on potential visual artifacts, noise patterns, lighting consistency, and anatomical abnormalities often found in AI images.
    Be professional and technical yet accessible. Use markdown for better readability.
    """

    try:
        completion = groq_client.chat.completions.create(
            model="llama-3.3-70b-versatile",
            messages=[{"role": "user", "content": prompt}],
            temperature=0.7,
            max_tokens=500
        )
        return completion.choices[0].message.content
    except Exception as e:
        return f"Warning: Summary generation failed ({str(e)}). \n\nDirect Classification: {label} ({confidence*100:.1f}% confidence)."


def _generate_text_summary(label: str, confidence: float, proba: np.ndarray, features: dict) -> str:
    """Generate a dynamic reasoning summary for text classification using Groq API."""
    prompt = f"""
    You are a Forensic Linguist. Analyze the following classification result and linguistic features
    extracted from a text to determine if it is AI-generated or human-written. Provide a professional reasoning summary.

    Classification Result: {label}
    Confidence: {confidence*100:.1f}%
    
    Linguistic Features:
    - Word Count: {features['word_count']}
    - Sentence Count: {features['sentence_count']}
    - Avg Word Length: {features['avg_word_length']}
    - Avg Sentence Length: {features['avg_sentence_length']}
    - Sentence Length standard deviation: {features['sentence_length_std']}
    - Vocabulary Richness (TTR): {features['vocabulary_richness']}
    - Bigram Repetition: {features['bigram_repetition']}

    Model Probabilities:
    - AI Generated: {proba[0]*100:.1f}%
    - Human Written: {proba[1]*100:.1f}%

    Explain the reasoning based on things like 'perplexity', 'burstiness' (sentence length variation), 
    vocabulary diversity, and repetition patterns. Be technical but clear. Use markdown for readability.
    """

    try:
        completion = groq_client.chat.completions.create(
            model="llama-3.3-70b-versatile",
            messages=[{"role": "user", "content": prompt}],
            temperature=0.7,
            max_tokens=600
        )
        return completion.choices[0].message.content
    except Exception as e:
        return f"Warning: Summary generation failed ({str(e)}). \n\nDirect Classification: {label} ({confidence*100:.1f}% confidence)."
