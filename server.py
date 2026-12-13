"""Serve IBM Watson emotion detection through the supplied Flask interface."""

from flask import Flask, render_template, request
from requests import RequestException

from EmotionDetection import emotion_detector

app = Flask(__name__)


@app.get("/")
def render_index_page():
    """Render the course's emotion detection page."""
    return render_template("index.html")


@app.get("/emotionDetector")
def detect_emotion():
    """Send Watson's scores to the browser or display a readable error."""
    try:
        result = emotion_detector(request.args.get("textToAnalyze", ""))
    except (RequestException, KeyError, IndexError, TypeError, ValueError):
        app.logger.warning("Watson emotion scores are unavailable.", exc_info=True)
        return "Emotion detection is temporarily unavailable. Please try again.", 502

    dominant = result["dominant_emotion"]
    if dominant is None:
        return "Invalid text! Please try again!"

    scores = ", ".join(
        f"'{emotion}': {result[emotion]}"
        for emotion in ("anger", "disgust", "fear", "joy")
    )
    return (
        f"For the given statement, the system response is {scores} "
        f"and 'sadness': {result['sadness']}. The dominant emotion is {dominant}."
    )


if __name__ == "__main__":
    app.run(host="127.0.0.1", port=5000)
