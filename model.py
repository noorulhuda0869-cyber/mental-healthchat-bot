"""
model.py — Mental Health Chatbot AI Model
==========================================
Handles:
  - Intent classification using TF-IDF + Neural Network
  - Emotion detection using keyword + pattern matching
  - Confidence scoring
  - Multilingual preprocessing (English + Urdu)
"""

import json
import os
import re
import pickle
import random
import numpy as np

# ─── NLP / ML imports ──────────────────────────────────────────────────────────
import nltk
from nltk.tokenize import word_tokenize
from nltk.corpus import stopwords
from nltk.stem import WordNetLemmatizer

from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.neural_network import MLPClassifier
from sklearn.preprocessing import LabelEncoder
from sklearn.pipeline import Pipeline
from sklearn.model_selection import train_test_split
from sklearn.metrics import classification_report

# Download required NLTK data
for pkg in ["punkt", "stopwords", "wordnet", "omw-1.4", "punkt_tab"]:
    try:
        nltk.download(pkg, quiet=True)
    except Exception:
        pass

# ─── Emotion keywords ──────────────────────────────────────────────────────────
EMOTION_KEYWORDS = {
    "sad": [
        "sad", "depress", "cry", "hopeless", "empty", "alone", "lost",
        "worthless", "failure", "heartbreak", "grief", "miserable", "unhappy",
        "اداس", "دکھی", "رونا", "تنہا", "ناامید"
    ],
    "anxious": [
        "anxious", "anxiety", "worry", "panic", "nervous", "fear", "scared",
        "uneasy", "dread", "terror", "overwhelm", "racing", "phobia",
        "پریشان", "گھبراہٹ", "ڈر", "خوف"
    ],
    "stressed": [
        "stress", "pressure", "burnout", "exhausted", "overwhelm", "burden",
        "deadline", "tired", "cope", "drain", "too much", "can't handle",
        "تناؤ", "تھکاوٹ", "بوجھ", "پریشانی"
    ],
    "angry": [
        "angry", "anger", "furious", "rage", "mad", "hate", "frustrated",
        "irritat", "annoy", "unfair", "scream", "boiling",
        "غصہ", "ناراض", "چڑچڑا"
    ],
    "happy": [
        "happy", "joy", "excited", "grateful", "good", "great", "amazing",
        "wonderful", "fantastic", "blessed", "content", "positive",
        "خوش", "خوشی", "اچھا", "بہترین"
    ],
    "distressed": [
        "die", "dead", "hurt myself", "end it", "disappear", "give up",
        "not worth", "nobody miss", "better off without", "can't go on"
    ],
    "lonely": [
        "lonely", "alone", "isolated", "no friends", "no one", "invisible",
        "disconnected", "nobody cares", "unloved",
        "اکیلا", "تنہائی", "کوئی نہیں"
    ],
    "neutral": []
}


class EmotionDetector:
    """Detects user emotion from text using keyword matching + scoring."""

    def detect(self, text: str) -> dict:
        text_lower = text.lower()
        scores = {emotion: 0 for emotion in EMOTION_KEYWORDS}

        for emotion, keywords in EMOTION_KEYWORDS.items():
            for kw in keywords:
                if kw in text_lower:
                    # Distress keywords get extra weight
                    scores[emotion] += 3 if emotion == "distressed" else 1

        # Distress override — always surfaces if detected
        if scores["distressed"] > 0:
            return {"emotion": "distressed", "confidence": 1.0}

        top_emotion = max(scores, key=scores.get)
        total = sum(scores.values()) or 1
        confidence = scores[top_emotion] / total if scores[top_emotion] > 0 else 0.3

        if scores[top_emotion] == 0:
            top_emotion = "neutral"

        return {"emotion": top_emotion, "confidence": round(confidence, 2)}


class TextPreprocessor:
    """Cleans and normalizes user text."""

    def __init__(self):
        self.lemmatizer = WordNetLemmatizer()
        try:
            self.stop_words = set(stopwords.words("english"))
        except Exception:
            self.stop_words = set()

    def preprocess(self, text: str) -> str:
        # Lowercase
        text = text.lower().strip()
        # Remove special characters but keep Urdu/Arabic script
        text = re.sub(r"[^\w\s\u0600-\u06FF]", " ", text)
        # Tokenize
        try:
            tokens = word_tokenize(text)
        except Exception:
            tokens = text.split()
        # Lemmatize English tokens
        tokens = [self.lemmatizer.lemmatize(t) for t in tokens
                  if t not in self.stop_words and len(t) > 1]
        return " ".join(tokens) if tokens else text


class IntentClassifier:
    """
    TF-IDF + MLP Neural Network intent classifier.
    Falls back to keyword matching if model confidence is low.
    """

    def __init__(self, intents_path: str = "intents.json"):
        self.intents_path = intents_path
        self.preprocessor = TextPreprocessor()
        self.model = None
        self.label_encoder = LabelEncoder()
        self.intents_data = None
        self.confidence_threshold = 0.35

    def load_intents(self):
        with open(self.intents_path, "r", encoding="utf-8") as f:
            self.intents_data = json.load(f)
        return self.intents_data

    def prepare_training_data(self):
        texts, labels = [], []
        for intent in self.intents_data["intents"]:
            for pattern in intent["patterns"]:
                texts.append(self.preprocessor.preprocess(pattern))
                labels.append(intent["tag"])
        return texts, labels

    def train(self):
        """Train the intent classifier."""
        self.load_intents()
        texts, labels = self.prepare_training_data()

        # Encode labels
        y = self.label_encoder.fit_transform(labels)

        # Build pipeline: TF-IDF → MLP
        self.model = Pipeline([
            ("tfidf", TfidfVectorizer(
                ngram_range=(1, 2),
                max_features=5000,
                sublinear_tf=True
            )),
            ("clf", MLPClassifier(
                hidden_layer_sizes=(256, 128, 64),
                activation="relu",
                solver="adam",
                max_iter=500,
                random_state=42,
                early_stopping=True,
                validation_fraction=0.15
            ))
        ])

        # Train/test split for evaluation
        if len(set(labels)) > 1 and len(texts) > 10:
            X_train, X_test, y_train, y_test = train_test_split(
                texts, y, test_size=0.2, random_state=42, stratify=y
            )
            self.model.fit(X_train, y_train)
            y_pred = self.model.predict(X_test)
            target_names = self.label_encoder.classes_
            print("\n📊 Model Evaluation:")
            print(classification_report(y_test, y_pred,
                                         target_names=target_names,
                                         zero_division=0))
        else:
            self.model.fit(texts, y)

        print("✅ Intent classifier trained successfully.")
        return self.model

    def predict(self, text: str) -> dict:
        """Predict intent with confidence score."""
        processed = self.preprocessor.preprocess(text)

        if self.model is None:
            return {"intent": "identity_questions", "confidence": 0.0}

        proba = self.model.predict_proba([processed])[0]
        top_idx = np.argmax(proba)
        confidence = float(proba[top_idx])
        intent = self.label_encoder.inverse_transform([top_idx])[0]

        # Low confidence fallback
        if confidence < self.confidence_threshold:
            intent = self._keyword_fallback(text)
            confidence = 0.4

        return {"intent": intent, "confidence": round(confidence, 2)}

    def _keyword_fallback(self, text: str) -> str:
        """Simple keyword-based fallback intent detection."""
        text_lower = text.lower()
        fallback_map = {
            "sadness": ["sad", "depress", "cry", "hopeless", "اداس"],
            "anxiety": ["anxious", "anxiety", "panic", "worry", "پریشان"],
            "stress": ["stress", "overwhelm", "burnout", "تناؤ"],
            "anger": ["angry", "furious", "hate", "غصہ"],
            "happiness": ["happy", "great", "wonderful", "خوش"],
            "self_harm_risk": ["die", "hurt myself", "end it", "disappear"],
            "loneliness": ["lonely", "alone", "no one", "اکیلا"],
            "breathing_exercise": ["calm", "breathe", "relax", "سکون"],
            "greeting": ["hello", "hi", "hey", "السلام"],
            "goodbye": ["bye", "goodbye", "خدا حافظ"],
            "thanks": ["thank", "شکریہ"],
        }
        for intent, keywords in fallback_map.items():
            if any(kw in text_lower for kw in keywords):
                return intent
        return "coping_strategies"

    def get_response(self, intent_tag: str) -> str:
        """Get a random response for a given intent tag."""
        if self.intents_data is None:
            self.load_intents()
        for intent in self.intents_data["intents"]:
            if intent["tag"] == intent_tag:
                return random.choice(intent["responses"])
        return "I'm here with you. Would you like to share more about how you're feeling? 💙"

    def save(self, path: str = "model/chatbot_model.pkl"):
        """Persist the trained model to disk."""
        os.makedirs(os.path.dirname(path), exist_ok=True)
        with open(path, "wb") as f:
            pickle.dump({
                "model": self.model,
                "label_encoder": self.label_encoder,
                "intents_data": self.intents_data
            }, f)
        print(f"💾 Model saved to {path}")

    def load(self, path: str = "model/chatbot_model.pkl"):
        """Load a previously trained model."""
        with open(path, "rb") as f:
            data = pickle.load(f)
        self.model = data["model"]
        self.label_encoder = data["label_encoder"]
        self.intents_data = data["intents_data"]
        print("✅ Model loaded successfully.")


# ─── Quick smoke test ──────────────────────────────────────────────────────────
if __name__ == "__main__":
    classifier = IntentClassifier("intents.json")
    classifier.train()
    classifier.save()

    detector = EmotionDetector()
    tests = [
        "I feel so sad and hopeless today",
        "I'm really anxious about my exams",
        "I'm so angry at everything",
        "Hello there!",
        "Thank you so much for your help",
    ]
    print("\n🧪 Quick Predictions:")
    for t in tests:
        intent_result = classifier.predict(t)
        emotion_result = detector.detect(t)
        print(f"  Input   : {t}")
        print(f"  Intent  : {intent_result['intent']} ({intent_result['confidence']:.0%})")
        print(f"  Emotion : {emotion_result['emotion']} ({emotion_result['confidence']:.0%})")
        print(f"  Response: {classifier.get_response(intent_result['intent'])[:80]}...")
        print()
