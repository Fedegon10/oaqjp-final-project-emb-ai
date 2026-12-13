"""Unit tests for the EmotionDetection package."""

import unittest
from unittest.mock import Mock, patch

from EmotionDetection import emotion_detector


class TestEmotionDetector(unittest.TestCase):
    """Test the Watson emotion detector response handling."""

    @patch("EmotionDetection.emotion_detection.requests.post")
    def test_joy_is_dominant(self, mock_post):
        """The detector identifies joy when its score is highest."""
        mock_response = Mock()
        mock_response.status_code = 200
        mock_response.json.return_value = {
            "emotionPredictions": [{
                "emotion": {
                    "anger": 0.01, "disgust": 0.02, "fear": 0.03,
                    "joy": 0.90, "sadness": 0.04
                }
            }]
        }
        mock_post.return_value = mock_response
        result = emotion_detector("I love this new technology.")
        self.assertEqual(result["dominant_emotion"], "joy")
        self.assertEqual(result["joy"], 0.90)

    @patch("EmotionDetection.emotion_detection.requests.post")
    def test_anger_is_dominant(self, mock_post):
        """The detector identifies anger when its score is highest."""
        mock_response = Mock()
        mock_response.status_code = 200
        mock_response.json.return_value = {
            "emotionPredictions": [{
                "emotion": {
                    "anger": 0.91, "disgust": 0.02, "fear": 0.03,
                    "joy": 0.01, "sadness": 0.04
                }
            }]
        }
        mock_post.return_value = mock_response
        result = emotion_detector("I hate working long hours.")
        self.assertEqual(result["dominant_emotion"], "anger")

    @patch("EmotionDetection.emotion_detection.requests.post")
    def test_bad_request_returns_empty_scores(self, mock_post):
        """A Watson HTTP 400 response returns the empty result."""
        mock_response = Mock()
        mock_response.status_code = 400
        mock_post.return_value = mock_response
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
