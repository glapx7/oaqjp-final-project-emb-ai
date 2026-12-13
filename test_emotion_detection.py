"""Verify the Watson response contract and the Flask routes."""

import os
import unittest
from unittest.mock import patch

import requests

from EmotionDetection import emotion_detector
from EmotionDetection.emotion_detection import EMOTIONS, WATSON_HEADERS, WATSON_URL
from server import app

EXAMPLES = {
    "I am glad this happened": "joy",
    "I am really mad about this": "anger",
    "I feel disgusted just hearing about this": "disgust",
    "I am so sad about this": "sadness",
    "I am really afraid that this will happen": "fear",
}


class EmotionDetectorTests(unittest.TestCase):
    """Check response parsing and input validation without network access."""

    @patch("EmotionDetection.emotion_detection.requests.post")
    def test_extracts_the_highest_score(self, post):
        """Check each possible dominant emotion and the outgoing request."""
        for text, expected in EXAMPLES.items():
            with self.subTest(expected=expected):
                scores = {emotion: 0.1 for emotion in EMOTIONS}
                scores[expected] = 0.9
                post.return_value.json.return_value = {
                    "emotionPredictions": [{"emotion": scores}]
                }
                self.assertEqual(
                    emotion_detector(text), {**scores, "dominant_emotion": expected}
                )
                post.assert_called_with(
                    WATSON_URL,
                    headers=WATSON_HEADERS,
                    json={"raw_document": {"text": text}},
                    timeout=15,
                )

    @patch("EmotionDetection.emotion_detection.requests.post")
    def test_blank_input_is_not_sent(self, post):
        """Handle empty and whitespace-only input without calling Watson."""
        expected = dict.fromkeys((*EMOTIONS, "dominant_emotion"))
        for text in (None, "", " \t"):
            self.assertEqual(emotion_detector(text), expected)
        post.assert_not_called()

    @patch("EmotionDetection.emotion_detection.requests.post")
    def test_bad_request_returns_empty_scores(self, post):
        """Handle Watson's documented 400 response."""
        post.return_value.status_code = 400
        self.assertEqual(
            emotion_detector("rejected input"), dict.fromkeys((*EMOTIONS, "dominant_emotion"))
        )


class FlaskTests(unittest.TestCase):
    """Check the homepage, response text and errors."""

    def setUp(self):
        self.client = app.test_client()

    def test_homepage(self):
        self.assertIn(b"NLP - Emotion Detection", self.client.get("/").data)

    def test_blank_message(self):
        response = self.client.get("/emotionDetector")
        self.assertEqual(response.status_code, 200)
        self.assertEqual(response.text, "Invalid text! Please try again!")

    @patch("server.emotion_detector")
    def test_formatted_response(self, detector):
        scores = dict.fromkeys(EMOTIONS, 0.1)
        detector.return_value = {**scores, "joy": 0.9, "dominant_emotion": "joy"}
        response = self.client.get("/emotionDetector", query_string={"textToAnalyze": "Fun & games"})
        detector.assert_called_once_with("Fun & games")
        self.assertEqual(
            response.text,
            "For the given statement, the system response is 'anger': 0.1, "
            "'disgust': 0.1, 'fear': 0.1, 'joy': 0.9 and 'sadness': 0.1. "
            "The dominant emotion is joy.",
        )

    @patch("server.emotion_detector", side_effect=requests.Timeout)
    def test_watson_unavailable(self, _detector):
        with self.assertLogs(app.logger, "WARNING"):
            response = self.client.get("/emotionDetector", query_string={"textToAnalyze": "Fun"})
        self.assertEqual(response.status_code, 502)
        self.assertIn("temporarily unavailable", response.text)


@unittest.skipUnless(os.environ.get("WATSON_LIVE") == "1", "Watson integration is opt-in")
class WatsonLiveTests(unittest.TestCase):
    """Validate the lab's five sample phrases against IBM Watson."""

    def test_expected_emotions(self):
        for text, expected in EXAMPLES.items():
            with self.subTest(expected=expected):
                self.assertEqual(emotion_detector(text)["dominant_emotion"], expected)


if __name__ == "__main__":
    unittest.main()
