"""Emotion detection client for the IBM Watson NLP service."""

import requests

WATSON_URL = (
    "https://sn-watson-emotion.labs.skills.network/"
    "v1/watson.runtime.nlp.v1/NlpService/EmotionPredict"
)
MODEL_ID = "emotion_aggregated-workflow_lang_en_stock"
EMPTY_RESULT = {
    "anger": None,
    "disgust": None,
    "fear": None,
    "joy": None,
    "sadness": None,
    "dominant_emotion": None,
}


def emotion_detector(text_to_analyze):
    """Return five emotion scores and the dominant emotion for input text."""
    if not isinstance(text_to_analyze, str) or not text_to_analyze.strip():
        return EMPTY_RESULT.copy()

    headers = {"grpc-metadata-mm-model-id": MODEL_ID}
    payload = {"raw_document": {"text": text_to_analyze}}
    response = requests.post(
        WATSON_URL, json=payload, headers=headers, timeout=30
    )
    if response.status_code == 400:
        return EMPTY_RESULT.copy()

    response.raise_for_status()
    prediction = response.json()["emotionPredictions"][0]["emotion"]
    dominant_emotion = max(prediction, key=prediction.get)
    return {
        "anger": prediction["anger"],
        "disgust": prediction["disgust"],
        "fear": prediction["fear"],
        "joy": prediction["joy"],
        "sadness": prediction["sadness"],
        "dominant_emotion": dominant_emotion,
    }
