"""
train.py — Training Script for Mental Health Chatbot
=====================================================
Run this script once to train and save the model.

Usage:
    python train.py
    python train.py --intents path/to/intents.json --output path/to/model.pkl
"""

import argparse
import sys
import os

# Ensure parent dir is on path
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from model import IntentClassifier, EmotionDetector


def train(intents_path: str = "intents.json",
          model_output: str = "model/chatbot_model.pkl"):
    """Full training pipeline."""

    print("=" * 60)
    print("  🧠  SERENE — Mental Health Chatbot Training")
    print("=" * 60)

    # ── Step 1: Load intents ──────────────────────────────────
    print("\n[1/4] Loading intents dataset...")
    classifier = IntentClassifier(intents_path)
    data = classifier.load_intents()
    total_patterns = sum(len(i["patterns"]) for i in data["intents"])
    total_intents = len(data["intents"])
    print(f"  ✓ {total_intents} intents loaded")
    print(f"  ✓ {total_patterns} training patterns found")

    # ── Step 2: Train classifier ─────────────────────────────
    print("\n[2/4] Training TF-IDF + MLP classifier...")
    classifier.train()

    # ── Step 3: Save model ───────────────────────────────────
    print("\n[3/4] Saving trained model...")
    classifier.save(model_output)

    # ── Step 4: Validate with sample inputs ──────────────────
    print("\n[4/4] Running validation tests...")
    detector = EmotionDetector()
    test_cases = [
        ("I feel so sad and empty", "sadness", "sad"),
        ("I am very anxious about tomorrow", "anxiety", "anxious"),
        ("Hello!", "greeting", "neutral"),
        ("Thank you for helping me", "thanks", "happy"),
        ("I'm really stressed with exams", "stress", "stressed"),
        ("I am so angry right now", "anger", "angry"),
        ("I feel lonely and isolated", "loneliness", "sad"),
        ("Help me calm down", "breathing_exercise", "anxious"),
    ]

    print(f"\n  {'Input':<42} {'Intent':<22} {'Emotion':<12} {'Conf'}")
    print(f"  {'-'*42} {'-'*22} {'-'*12} {'-'*6}")
    passed = 0
    for text, expected_intent, expected_emotion in test_cases:
        intent_r = classifier.predict(text)
        emotion_r = detector.detect(text)
        match = "✓" if intent_r["intent"] == expected_intent else "~"
        if intent_r["intent"] == expected_intent:
            passed += 1
        print(f"  {match} {text:<40} {intent_r['intent']:<22} "
              f"{emotion_r['emotion']:<12} {intent_r['confidence']:.0%}")

    print(f"\n  ✅ Accuracy on test cases: {passed}/{len(test_cases)} "
          f"({passed/len(test_cases):.0%})")
    print("\n" + "=" * 60)
    print("  Training complete! Run `python app.py` to start the server.")
    print("=" * 60 + "\n")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(
        description="Train the Serene Mental Health Chatbot model"
    )
    parser.add_argument(
        "--intents", default="intents.json",
        help="Path to intents.json dataset (default: intents.json)"
    )
    parser.add_argument(
        "--output", default="model/chatbot_model.pkl",
        help="Output path for trained model (default: model/chatbot_model.pkl)"
    )
    args = parser.parse_args()
    train(args.intents, args.output)
