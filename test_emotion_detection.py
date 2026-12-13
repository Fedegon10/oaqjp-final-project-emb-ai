"""Unit tests for the EmotionDetection package."""

import unittest
from unittest.mock import Mock, patch

from EmotionDetection import emotion_detector


class TestEmotionDetector(unittest.TestCase):
    """Test all emotion categories and error handling."""

    def mock_watson_response(self, scores):
        """Create a mocked successful Watson NLP response."""
        response = Mock()
        response.status_code = 200
        response.json.return_value = {
            "emotionPredictions": [{"emotion": scores}]
        }
        return response

    @patch("EmotionDetection.emotion_detection.requests.post")
    def test_joy_is_dominant(self, mock_post):
        """The detector identifies joy as the dominant emotion."""
        scores = {
            "anger": 0.01, "disgust": 0.02, "fear": 0.03,
            "joy": 0.90, "sadness": 0.04
        }
        mock_post.return_value = self.mock_watson_response(scores)
        result = emotion_detector("I love this new technology.")
        self.assertEqual(result["dominant_emotion"], "joy")
        self.assertEqual(result["joy"], 0.90)

    @patch("EmotionDetection.emotion_detection.requests.post")
    def test_anger_is_dominant(self, mock_post):
        """The detector identifies anger as the dominant emotion."""
        scores = {
            "anger": 0.91, "disgust": 0.02, "fear": 0.03,
            "joy": 0.01, "sadness": 0.04
        }
        mock_post.return_value = self.mock_watson_response(scores)
        result = emotion_detector("I hate working long hours.")
        self.assertEqual(result["dominant_emotion"], "anger")

    @patch("EmotionDetection.emotion_detection.requests.post")
    def test_disgust_is_dominant(self, mock_post):
        """The detector identifies disgust as the dominant emotion."""
        scores = {
            "anger": 0.02, "disgust": 0.90, "fear": 0.03,
            "joy": 0.01, "sadness": 0.05
        }
        mock_post.return_value = self.mock_watson_response(scores)
        result = emotion_detector("That is absolutely revolting.")
        self.assertEqual(result["dominant_emotion"], "disgust")

    @patch("EmotionDetection.emotion_detection.requests.post")
    def test_fear_is_dominant(self, mock_post):
        """The detector identifies fear as the dominant emotion."""
        scores = {
            "anger": 0.02, "disgust": 0.03, "fear": 0.90,
            "joy": 0.01, "sadness": 0.05
        }
        mock_post.return_value = self.mock_watson_response(scores)
        result = emotion_detector("I am terrified.")
        self.assertEqual(result["dominant_emotion"], "fear")

    @patch("EmotionDetection.emotion_detection.requests.post")
    def test_sadness_is_dominant(self, mock_post):
        """The detector identifies sadness as the dominant emotion."""
        scores = {
            "anger": 0.02, "disgust": 0.03, "fear": 0.05,
            "joy": 0.01, "sadness": 0.90
        }
        mock_post.return_value = self.mock_watson_response(scores)
        result = emotion_detector("I feel very unhappy.")
        self.assertEqual(result["dominant_emotion"], "sadness")

    @patch("EmotionDetection.emotion_detection.requests.post")
    def test_bad_request_returns_empty_scores(self, mock_post):
        """A Watson HTTP 400 response returns an empty result."""
        response = Mock()
        response.status_code = 400
        mock_post.return_value = response
        result = emotion_detector("invalid input")
        self.assertIsNone(result["dominant_emotion"])
        self.assertIsNone(result["anger"])

    @patch("EmotionDetection.emotion_detection.requests.post")
    def test_blank_input_does_not_call_service(self, mock_post):
        """Blank text is rejected before making an HTTP request."""
        result = emotion_detector("   ")
        mock_post.assert_not_called()
        self.assertIsNone(result["dominant_emotion"])


if __name__ == "__main__":
    unittest.main()
