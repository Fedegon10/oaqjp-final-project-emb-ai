"""Flask web application for IBM Watson emotion detection."""

from flask import Flask, jsonify, render_template, request

from EmotionDetection import emotion_detector

# Flask expects the application object to be named app.
# pylint: disable=invalid-name
app = Flask(__name__)


@app.route("/", methods=["GET"])
def home():
    """Render the emotion detection user interface."""
    return render_template("index.html")


@app.route("/emotionDetector", methods=["GET"])
def emotion_detector_route():
    """Analyze supplied text and return the emotion scores."""
    text_to_analyze = request.args.get("textToAnalyze", "")

    if not text_to_analyze.strip():
        return "Invalid text! Please try again!", 400

    result = emotion_detector(text_to_analyze)

    if result["dominant_emotion"] is None:
        return "Invalid text! Please try again!", 400

    return jsonify(result)


if __name__ == "__main__":
    app.run(host="0.0.0.0", port=5000, debug=False)
