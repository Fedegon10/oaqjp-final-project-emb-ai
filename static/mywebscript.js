"use strict";

async function RunSentimentAnalysis() {
    const input = document.getElementById("textToAnalyze").value;
    const output = document.getElementById("system_response");

    try {
        const query = new URLSearchParams({textToAnalyze: input});
        const response = await fetch("/emotionDetector?" + query.toString());
        const body = await response.text();
        if (!response.ok) {
            output.textContent = body;
            return;
        }
        const result = JSON.parse(body);
        output.textContent =
            "For the given statement, the dominant emotion is " +
            result.dominant_emotion + ".";
    } catch (error) {
        output.textContent = "Unable to analyze the text. Please try again.";
    }
}
