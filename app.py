"""
app.py — Serene Mental Health Chatbot Backend
==============================================
Flask REST API that powers the chatbot.

Endpoints:
  GET  /              → Serve chat UI
  POST /chat          → Process user message, return bot response
  GET  /history       → Get conversation history for session
  POST /export        → Export chat history (json or txt)
  POST /clear         → Clear session history
  GET  /health        → Health check
"""

import os
import sys
import uuid
import traceback
from flask import Flask, request, jsonify, render_template, send_from_directory

# ─── Local imports ─────────────────────────────────────────────────────────────
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from model import IntentClassifier, EmotionDetector
from utils import (
    validate_input, contains_crisis_language,
    SessionStore, get_emotion_emoji, now_str, detect_language
)

# ─── App setup ─────────────────────────────────────────────────────────────────
app = Flask(__name__, template_folder="templates", static_folder="static")
app.secret_key = os.environ.get("SECRET_KEY", "serene-mental-health-2024")

# ─── Global objects ────────────────────────────────────────────────────────────
MODEL_PATH = "model/chatbot_model.pkl"
classifier = IntentClassifier("intents.json")
emotion_detector = EmotionDetector()
session_store = SessionStore()

# ─── Load or train model ───────────────────────────────────────────────────────
def load_or_train_model():
    if os.path.exists(MODEL_PATH):
        try:
            classifier.load(MODEL_PATH)
            print("✅ Model loaded from disk.")
            return
        except Exception as e:
            print(f"⚠️  Could not load model ({e}). Retraining...")
    print("🔄 Training model from scratch...")
    classifier.load_intents()
    classifier.train()
    classifier.save(MODEL_PATH)


# ─── Routes ────────────────────────────────────────────────────────────────────

@app.route("/")
def index():
    """Serve the main chat UI."""
    return render_template("index.html")


@app.route("/health")
def health():
    return jsonify({
        "status": "ok",
        "model": "loaded" if classifier.model else "not loaded",
        "active_sessions": session_store.count()
    })


@app.route("/chat", methods=["POST"])
def chat():
    """
    Main chat endpoint.
    Expects JSON: { "message": str, "session_id": str (optional) }
    Returns JSON: { "response": str, "emotion": str, "intent": str,
                    "confidence": float, "session_id": str, "emoji": str }
    """
    try:
        data = request.get_json(force=True) or {}
        raw_message = data.get("message", "")
        session_id = data.get("session_id") or str(uuid.uuid4())

        # ── Input validation ───────────────────────────────────
        validation = validate_input(raw_message)
        if not validation["valid"]:
            return jsonify({
                "response": "Please type something — I'm here to listen. 💙",
                "emotion": "neutral",
                "intent": "fallback",
                "confidence": 0.0,
                "session_id": session_id,
                "emoji": "💙"
            })

        message = validation["sanitized"]

        # ── Crisis detection (highest priority) ────────────────
        if contains_crisis_language(message):
            session = session_store.get_or_create(session_id)
            crisis_response = (
                "I'm really glad you told me this, and I take what you're saying "
                "seriously. What you're feeling right now is extremely painful, and "
                "it makes sense that you want the pain to stop — but I don't want "
                "you to be hurt. 💙\n\n"
                "Please reach out to someone you trust right now — a family member, "
                "a close friend, or a counselor at your school or workplace. "
                "You deserve real human support. You matter more than you know.\n\n"
                "Is there someone close to you that you feel safe with? I'm right "
                "here with you."
            )
            session.add_message("user", message, emotion="distressed",
                                 intent="self_harm_risk", confidence=1.0)
            session.add_message("bot", crisis_response, emotion="distressed")
            return jsonify({
                "response": crisis_response,
                "emotion": "distressed",
                "intent": "self_harm_risk",
                "confidence": 1.0,
                "session_id": session_id,
                "emoji": "💙",
                "crisis": True
            })

        # ── Emotion detection ──────────────────────────────────
        emotion_result = emotion_detector.detect(message)
        emotion = emotion_result["emotion"]

        # ── Intent classification ──────────────────────────────
        intent_result = classifier.predict(message)
        intent = intent_result["intent"]
        confidence = intent_result["confidence"]

        # ── Get response ───────────────────────────────────────
        bot_response = classifier.get_response(intent)

        # ── Context-aware tweaks ───────────────────────────────
        session = session_store.get_or_create(session_id)
        last_emotion = session.get_last_emotion()

        # If emotion improved, acknowledge it
        positive_emotions = {"happy", "neutral"}
        negative_emotions = {"sad", "anxious", "stressed", "angry", "lonely"}
        if (last_emotion in negative_emotions and emotion in positive_emotions
                and intent not in ("greeting", "goodbye")):
            bot_response = (
                "I'm really glad to hear you're feeling a bit better. 🌟 "
                + bot_response
            )

        # ── Save to session ────────────────────────────────────
        session.add_message("user", message, emotion=emotion,
                             intent=intent, confidence=confidence)
        session.add_message("bot", bot_response, emotion=emotion)

        return jsonify({
            "response": bot_response,
            "emotion": emotion,
            "intent": intent,
            "confidence": round(confidence, 2),
            "session_id": session_id,
            "emoji": get_emotion_emoji(emotion),
            "language": detect_language(message),
            "crisis": False
        })

    except Exception as e:
        traceback.print_exc()
        return jsonify({
            "response": "I'm having a small technical moment. "
                        "Please try again — I'm still here for you. 💙",
            "emotion": "neutral",
            "intent": "error",
            "confidence": 0.0,
            "session_id": data.get("session_id", ""),
            "emoji": "💙",
            "crisis": False
        }), 200  # Return 200 so UI handles it gracefully


@app.route("/history", methods=["GET"])
def history():
    """Return conversation history for a session."""
    session_id = request.args.get("session_id", "")
    session = session_store.get(session_id)
    if not session:
        return jsonify({"history": [], "session_id": session_id})
    return jsonify({
        "history": session.get_history(),
        "session_id": session_id,
        "emotion_journey": session.emotion_history
    })


@app.route("/export", methods=["POST"])
def export_chat():
    """Export chat history as JSON or plain text."""
    data = request.get_json(force=True) or {}
    session_id = data.get("session_id", "")
    fmt = data.get("format", "json")  # "json" or "txt"

    session = session_store.get(session_id)
    if not session:
        return jsonify({"error": "Session not found"}), 404

    if fmt == "txt":
        return jsonify({
            "content": session.export_txt(),
            "filename": f"serene_chat_{session_id[:8]}.txt",
            "format": "txt"
        })
    return jsonify({
        "content": session.export_json(),
        "filename": f"serene_chat_{session_id[:8]}.json",
        "format": "json"
    })


@app.route("/clear", methods=["POST"])
def clear_session():
    """Clear session history."""
    data = request.get_json(force=True) or {}
    session_id = data.get("session_id", "")
    session_store.delete(session_id)
    return jsonify({"cleared": True, "session_id": session_id})


# ─── Main ──────────────────────────────────────────────────────────────────────
if __name__ == "__main__":
    load_or_train_model()
    port = int(os.environ.get("PORT", 5000))
    print(f"\n🌿 Serene is running → http://localhost:{port}\n")
    app.run(host="0.0.0.0", port=port, debug=False)
