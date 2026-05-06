from flask import Flask, request, jsonify
import requests
import base64
import time
import random
import os

app = Flask(__name__)

GEMINI_API_KEY = os.environ.get("GEMINI_API_KEY")

GEMINI_URL = (
    "https://generativelanguage.googleapis.com/v1/models/"
    "gemini-2.5-pro:generateContent?key="
    + GEMINI_API_KEY
)

GEMINI_URL_FLASH = (
    "https://generativelanguage.googleapis.com/v1/models/"
    "gemini-2.0-flash:generateContent?key="
    + GEMINI_API_KEY
)

# -----------------------------
# Call Gemini with retry
# -----------------------------
def call_model(url, payload):
    for _ in range(2):
        res = requests.post(url, json=payload).json()
        if "error" not in res:
            return res
        time.sleep(1)
    return res


# -----------------------------
# Extract answer letter
# -----------------------------
def extract_letter(text):
    if not text:
        return "?"
    text = text.upper()

    for letter in ["A", "B", "C", "D"]:
        if letter in text:
            return letter

    return "?"


# -----------------------------
# Single solve attempt
# -----------------------------
def solve_once(b64_image):
    payload = {
        "contents": [
            {
                "parts": [
                    {
                        "text": (
                            "Solve this multiple choice question carefully.\n"
                            "Check all options before answering.\n"
                            "Return ONLY A, B, C, or D."
                        )
                    },
                    {
                        "inline_data": {
                            "mime_type": "image/jpeg",
                            "data": b64_image
                        }
                    }
                ]
            }
        ],
        # 🔥 slight randomness for diversity
        "generationConfig": {
            "temperature": random.uniform(0.2, 0.6)
        }
    }

    result = call_model(GEMINI_URL, payload)

    # fallback if needed
    if "error" in result:
        result = call_model(GEMINI_URL_FLASH, payload)

    try:
        text = result["candidates"][0]["content"]["parts"][0]["text"]
    except:
        return "?"

    return extract_letter(text)


# -----------------------------
# MAIN ROUTE
# -----------------------------
@app.route("/analyze", methods=["POST"])
def analyze():
    try:
        image_bytes = request.data

        if not image_bytes:
            return jsonify({"answer": "?"})

        b64_image = base64.b64encode(image_bytes).decode("utf-8")

        # 🔥 MULTI-PASS VOTING
        answers = []

        for _ in range(3):
            ans = solve_once(b64_image)
            answers.append(ans)

        print("\nAttempts:", answers)

        # majority vote
        final = max(set(answers), key=answers.count)

        # if weak agreement, retry once more
        if answers.count(final) == 1:
            print("Low confidence, retrying...")
            extra = solve_once(b64_image)
            answers.append(extra)
            final = max(set(answers), key=answers.count)

        return jsonify({"answer": final})

    except Exception as e:
        print("Server error:", e)
        return jsonify({"answer": "?"})


@app.route("/", methods=["GET"])
def home():
    return "Blueberry Voting AI Server 🍇"

if __name__ == "__main__":
    port = int(os.environ.get("PORT", 10000))
    app.run(host="0.0.0.0", port=port)


