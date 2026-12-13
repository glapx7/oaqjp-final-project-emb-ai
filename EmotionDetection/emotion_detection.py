"""Detect the dominant emotion in English text with IBM Watson NLP."""

import requests

WATSON_URL = (
    "https://sn-watson-emotion.labs.skills.network"
    "/v1/watson.runtime.nlp.v1/NlpService/EmotionPredict"
)
WATSON_HEADERS = {
    "grpc-metadata-mm-model-id": "emotion_aggregated-workflow_lang_en_stock"
}
EMOTIONS = ("anger", "disgust", "fear", "joy", "sadness")


def emotion_detector(text_to_analyze):
    """Return scores and their dominant emotion, or empty scores for blank input."""
    empty_result = dict.fromkeys((*EMOTIONS, "dominant_emotion"))
    if not text_to_analyze or not text_to_analyze.strip():
        return empty_result

    response = requests.post(
        WATSON_URL,
        headers=WATSON_HEADERS,
        json={"raw_document": {"text": text_to_analyze}},
        timeout=15,
    )
    if response.status_code == 400:
        return empty_result

    response.raise_for_status()
    scores = response.json()["emotionPredictions"][0]["emotion"]
    result = {emotion: float(scores[emotion]) for emotion in EMOTIONS}
    return {**result, "dominant_emotion": max(result, key=result.__getitem__)}
