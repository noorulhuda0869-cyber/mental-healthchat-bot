"""
╔══════════════════════════════════════════════════════════════════╗
║  SERENE — AI Mental Health Chatbot                               ║
║  Complete Google Colab Setup — Run each cell in order            ║
╚══════════════════════════════════════════════════════════════════╝

INSTRUCTIONS:
  1. Open Google Colab: https://colab.research.google.com
  2. Create a New Notebook
  3. Copy each CELL below into a separate Colab code cell
  4. Run cells one by one from top to bottom
  5. After Cell 14 → your chatbot website is LIVE!

NOTE: Get your free ngrok token at https://ngrok.com (free signup)
"""

# ══════════════════════════════════════════════════════════════════
# CELL 1 — Install all required packages
# ══════════════════════════════════════════════════════════════════
"""
!pip install flask flask-cors nltk scikit-learn numpy pyngrok
print("✅ All packages installed!")
"""

# ══════════════════════════════════════════════════════════════════
# CELL 2 — Download NLTK language data
# ══════════════════════════════════════════════════════════════════
"""
import nltk
for pkg in ['punkt', 'stopwords', 'wordnet', 'omw-1.4', 'punkt_tab']:
    nltk.download(pkg, quiet=True)
print("✅ NLTK data downloaded!")
"""

# ══════════════════════════════════════════════════════════════════
# CELL 3 — Create project folder structure
# ══════════════════════════════════════════════════════════════════
"""
import os
os.makedirs('/content/chatbot/model', exist_ok=True)
os.makedirs('/content/chatbot/templates', exist_ok=True)
os.makedirs('/content/chatbot/static', exist_ok=True)
print("✅ Folders created!")
print(os.listdir('/content/chatbot'))
"""

# ══════════════════════════════════════════════════════════════════
# CELL 4 — Write intents.json
# (Run this cell — it creates the dataset file)
# ══════════════════════════════════════════════════════════════════
"""
intents_content = '''
{
  "intents": [
    {
      "tag": "greeting",
      "emotion": "neutral",
      "patterns": ["hello","hi","hey","good morning","good evening","hi there","السلام علیکم","ہیلو"],
      "responses": [
        "Hello! I'm so glad you're here. How are you feeling today? 💙",
        "Hi there! This is a safe space for you. What's on your mind?",
        "Hey! I'm here for you. How are you doing today?"
      ]
    },
    {
      "tag": "goodbye",
      "emotion": "neutral",
      "patterns": ["bye","goodbye","see you","take care","later","good night","خدا حافظ","الوداع"],
      "responses": [
        "Take care of yourself! Remember, you're stronger than you think. 💪",
        "Goodbye! Be kind to yourself today. I'm always here when you need to talk.",
        "See you soon! Remember to take things one step at a time. 🌟"
      ]
    },
    {
      "tag": "sadness",
      "emotion": "sad",
      "patterns": [
        "i feel sad","i am sad","i'm sad","feeling down","i feel depressed","i'm depressed",
        "everything is hopeless","i feel empty","i feel alone","i'm crying","i feel lost",
        "nothing matters","i feel worthless","no one cares about me","my heart hurts",
        "میں اداس ہوں","مجھے اداسی ہے","دل بھاری ہے","کچھ اچھا نہیں لگ رہا"
      ],
      "responses": [
        "I hear you, and I want you to know that your feelings are completely valid. Sadness is a natural part of life, and it takes courage to acknowledge it. Would you like to share what's been weighing on your heart? 💙",
        "I'm really sorry you're feeling this way. You're not alone in this — I'm right here with you. What has been going on in your life lately?",
        "Thank you for trusting me with how you feel. You matter deeply. What's been on your mind?"
      ]
    },
    {
      "tag": "anxiety",
      "emotion": "anxious",
      "patterns": [
        "i feel anxious","i'm anxious","i have anxiety","i'm worried","i feel nervous",
        "i can't stop worrying","i feel panicky","i'm panicking","my heart is racing",
        "i feel overwhelmed","i can't breathe properly","i feel scared","i'm afraid",
        "مجھے فکر ہے","پریشان ہوں","گھبراہٹ ہو رہی ہے","ڈر لگ رہا ہے"
      ],
      "responses": [
        "Anxiety can feel really overwhelming, and I'm glad you reached out. Let's try something together — take a slow, deep breath in for 4 counts... hold for 4... and breathe out for 4. You're safe right now. 🌿",
        "I understand that feeling of anxiety. Remember: you've gotten through difficult moments before. What's been causing the most worry lately?",
        "That anxious feeling is your mind trying to protect you. You're not in danger. Can you tell me what thoughts keep coming up for you?"
      ]
    },
    {
      "tag": "stress",
      "emotion": "stressed",
      "patterns": [
        "i'm so stressed","i feel stressed out","too much pressure","overwhelmed",
        "i can't handle this","too much to do","i'm burnt out","work stress",
        "study stress","exam stress","i'm exhausted","i can't cope","everything is too much",
        "بہت پریشانی ہے","تناؤ ہے","بہت تھکاوٹ ہے","کام بہت زیادہ ہے"
      ],
      "responses": [
        "It sounds like you're carrying a lot right now. Stress can make even simple things feel impossible. What feels most overwhelming right now? 🌱",
        "I hear you. Burnout and stress are very real. When did you last do something just for yourself?",
        "You're dealing with a lot, and it makes complete sense you're feeling this way. What's the one thing stressing you most right now?"
      ]
    },
    {
      "tag": "anger",
      "emotion": "angry",
      "patterns": [
        "i'm so angry","i feel angry","i'm furious","i'm frustrated","i want to scream",
        "i hate everything","i'm so mad","i can't stand this","i'm irritated","this is unfair",
        "غصہ آ رہا ہے","بہت غصہ ہے","ناراض ہوں"
      ],
      "responses": [
        "Your anger is valid — something has clearly hurt or frustrated you deeply. I'm not here to judge. Can you tell me what happened? 🔥",
        "It's okay to feel angry. Try this: clench your fists tight for 5 seconds, then release slowly. Now — what's going on?",
        "Anger often comes from a place of pain or injustice. What's the situation that brought you here?"
      ]
    },
    {
      "tag": "happiness",
      "emotion": "happy",
      "patterns": [
        "i feel happy","i'm so happy","i'm excited","great news","i'm doing well",
        "feeling good today","i'm grateful","life is good","i'm joyful",
        "خوش ہوں","بہت اچھا لگ رہا ہے","خوشی ہے"
      ],
      "responses": [
        "That's wonderful to hear! 🌟 Your happiness genuinely makes me smile. What's brought this joy into your life?",
        "Yay! It's so good to hear you're doing well. What happened that's making you feel this way?",
        "I love hearing this! You deserve to feel happy and at peace. Tell me what's going well! 🎉"
      ]
    },
    {
      "tag": "loneliness",
      "emotion": "sad",
      "patterns": [
        "i feel lonely","i'm so lonely","no one understands me","i have no friends",
        "i feel isolated","no one talks to me","i feel disconnected",
        "nobody cares about me","i'm all alone","i feel invisible",
        "اکیلا محسوس ہوتا ہے","کوئی نہیں سمجھتا","تنہائی ہے"
      ],
      "responses": [
        "Loneliness can feel so painful — like being in a crowd but feeling completely unseen. I'm here, and I truly see you. Tell me about yourself — what matters to you? 💙",
        "You're not alone right now, even though it might feel that way. I'm listening, and I genuinely care. How long have you been feeling this way?",
        "The fact that you're reaching out shows you want connection — that's beautiful. You deserve meaningful relationships. What's been making you feel so alone?"
      ]
    },
    {
      "tag": "self_harm_risk",
      "emotion": "distressed",
      "patterns": [
        "i want to hurt myself","i want to die","i don't want to live",
        "i'm thinking of ending it","life is not worth living","i want to disappear",
        "nobody would miss me","better off without me","i can't go on",
        "i want to give up on life","i hate being alive","i wish i was dead"
      ],
      "responses": [
        "I'm really glad you told me this, and I take what you're saying seriously. What you're feeling right now is extremely painful, and it makes sense you want the pain to stop — but I don't want you to be hurt. Please reach out to someone you trust — a family member, a close friend, or a counselor. You matter more than you know. 💙",
        "Thank you for trusting me with something so heavy. Please talk to someone close to you — a parent, sibling, friend, or teacher. You deserve real human support right now. Is there someone you feel safe with?"
      ]
    },
    {
      "tag": "breathing_exercise",
      "emotion": "anxious",
      "patterns": [
        "help me calm down","i need to relax","breathing exercise",
        "how do i calm down","help me breathe","i need to de-stress",
        "مجھے سکون چاہیے","پریشانی کم کرنی ہے"
      ],
      "responses": [
        "Let's do a calming exercise together right now 🌿\\n\\n**4-7-8 Breathing:**\\n• Breathe IN slowly for 4 counts\\n• HOLD your breath for 7 counts\\n• Breathe OUT slowly for 8 counts\\n\\nRepeat this 3-4 times. How do you feel after trying it?",
        "Try **Box Breathing** with me 🌊\\n\\n• Breathe IN for 4 counts\\n• HOLD for 4 counts\\n• Breathe OUT for 4 counts\\n• HOLD for 4 counts\\n\\nDo this 4 times. You're doing great. 💙"
      ]
    },
    {
      "tag": "coping_strategies",
      "emotion": "neutral",
      "patterns": [
        "how do i cope","coping strategies","how to feel better",
        "what can i do to help myself","tips for mental health",
        "how to deal with stress","self care tips","how to be happier",
        "خود کو بہتر محسوس کرنے کے طریقے"
      ],
      "responses": [
        "Here are some gentle strategies that can really help 🌱\\n\\n**Daily Habits:**\\n• Move your body — even a 10-min walk helps\\n• Get sunlight every morning\\n• Drink water and eat nourishing food\\n\\n**Emotional Tools:**\\n• Journal your thoughts\\n• Talk to someone you trust\\n• Practice gratitude — name 3 good things each day\\n\\nWhich of these feels most doable for you?",
        "Some things that genuinely support mental wellbeing 💙\\n\\n• **Connect** — reach out to a friend or family member\\n• **Move** — exercise releases natural mood-lifters\\n• **Create** — draw, cook, write, make something\\n• **Rest** — real rest, not just scrolling\\n• **Nature** — even sitting near a window helps"
      ]
    },
    {
      "tag": "affirmations",
      "emotion": "neutral",
      "patterns": [
        "i need encouragement","cheer me up","motivate me","i need strength",
        "give me hope","i need positivity","مجھے حوصلہ چاہیے","ہمت دو"
      ],
      "responses": [
        "You are more capable than you realize. Every single day you wake up and keep going — that takes real courage. You are not your worst days. 💙",
        "You have survived 100% of your hardest days so far. That's not nothing — that's everything. You are resilient, worthy of love, and deserving of peace. 🌟"
      ]
    },
    {
      "tag": "thanks",
      "emotion": "happy",
      "patterns": [
        "thank you","thanks","you helped me","this helped","i feel better",
        "thank you so much","شکریہ","بہت شکریہ"
      ],
      "responses": [
        "I'm really glad I could help, even a little. Remember, you did the hard part — you reached out and talked. 💙",
        "You're so welcome. Please don't hesitate to come back anytime. You deserve support and kindness — always. 🌟"
      ]
    },
    {
      "tag": "identity_questions",
      "emotion": "neutral",
      "patterns": [
        "who are you","what are you","are you a real person","are you human",
        "what is your name","what can you do","are you a bot","تم کون ہو"
      ],
      "responses": [
        "I'm Serene — an AI mental health companion. I'm not a human therapist, but I'm here to listen, support, and care for you with full attention and zero judgment. 💙 What's on your mind today?"
      ]
    }
  ]
}
'''

with open('/content/chatbot/intents.json', 'w', encoding='utf-8') as f:
    f.write(intents_content.strip())
print("✅ intents.json created!")
"""

# ══════════════════════════════════════════════════════════════════
# CELL 5 — Write model.py
# ══════════════════════════════════════════════════════════════════
"""
model_code = '''
import json, os, re, pickle, random
import numpy as np
import nltk
from nltk.tokenize import word_tokenize
from nltk.corpus import stopwords
from nltk.stem import WordNetLemmatizer
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.neural_network import MLPClassifier
from sklearn.preprocessing import LabelEncoder
from sklearn.pipeline import Pipeline

EMOTION_KEYWORDS = {
    "sad": ["sad","depress","cry","hopeless","empty","alone","lost","worthless","اداس","دکھی","رونا"],
    "anxious": ["anxious","anxiety","worry","panic","nervous","fear","scared","پریشان","گھبراہٹ","ڈر"],
    "stressed": ["stress","pressure","burnout","exhausted","overwhelm","deadline","تناؤ","تھکاوٹ"],
    "angry": ["angry","anger","furious","rage","mad","hate","frustrated","غصہ","ناراض"],
    "happy": ["happy","joy","excited","grateful","good","great","amazing","خوش","خوشی"],
    "distressed": ["die","dead","hurt myself","end it","disappear","give up","not worth","nobody miss"],
    "lonely": ["lonely","alone","isolated","no friends","no one","invisible","اکیلا","تنہائی"],
    "neutral": []
}

class EmotionDetector:
    def detect(self, text):
        text_lower = text.lower()
        scores = {e: 0 for e in EMOTION_KEYWORDS}
        for emotion, keywords in EMOTION_KEYWORDS.items():
            for kw in keywords:
                if kw in text_lower:
                    scores[emotion] += 3 if emotion == "distressed" else 1
        if scores["distressed"] > 0:
            return {"emotion": "distressed", "confidence": 1.0}
        top = max(scores, key=scores.get)
        total = sum(scores.values()) or 1
        conf = scores[top] / total if scores[top] > 0 else 0.3
        return {"emotion": top if scores[top] > 0 else "neutral", "confidence": round(conf, 2)}

class TextPreprocessor:
    def __init__(self):
        self.lemmatizer = WordNetLemmatizer()
        try: self.stop_words = set(stopwords.words("english"))
        except: self.stop_words = set()
    def preprocess(self, text):
        text = text.lower().strip()
        text = re.sub(r"[^\\w\\s\\u0600-\\u06FF]", " ", text)
        try: tokens = word_tokenize(text)
        except: tokens = text.split()
        tokens = [self.lemmatizer.lemmatize(t) for t in tokens if t not in self.stop_words and len(t) > 1]
        return " ".join(tokens) if tokens else text

class IntentClassifier:
    def __init__(self, intents_path="intents.json"):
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

    def train(self):
        self.load_intents()
        texts, labels = [], []
        for intent in self.intents_data["intents"]:
            for pattern in intent["patterns"]:
                texts.append(self.preprocessor.preprocess(pattern))
                labels.append(intent["tag"])
        y = self.label_encoder.fit_transform(labels)
        self.model = Pipeline([
            ("tfidf", TfidfVectorizer(ngram_range=(1,2), max_features=5000, sublinear_tf=True)),
            ("clf", MLPClassifier(hidden_layer_sizes=(256,128,64), activation="relu",
                                   max_iter=500, random_state=42, early_stopping=True))
        ])
        self.model.fit(texts, y)
        print("✅ Model trained!")

    def predict(self, text):
        processed = self.preprocessor.preprocess(text)
        if not self.model:
            return {"intent": "identity_questions", "confidence": 0.0}
        proba = self.model.predict_proba([processed])[0]
        top_idx = np.argmax(proba)
        confidence = float(proba[top_idx])
        intent = self.label_encoder.inverse_transform([top_idx])[0]
        if confidence < self.confidence_threshold:
            intent = self._keyword_fallback(text)
            confidence = 0.4
        return {"intent": intent, "confidence": round(confidence, 2)}

    def _keyword_fallback(self, text):
        text_lower = text.lower()
        fallback_map = {
            "sadness": ["sad","depress","cry","اداس"],
            "anxiety": ["anxious","panic","worry","پریشان"],
            "stress": ["stress","overwhelm","تناؤ"],
            "anger": ["angry","furious","غصہ"],
            "happiness": ["happy","great","خوش"],
            "self_harm_risk": ["die","hurt myself","end it"],
            "loneliness": ["lonely","alone","اکیلا"],
            "breathing_exercise": ["calm","breathe","relax"],
            "greeting": ["hello","hi","السلام"],
            "goodbye": ["bye","goodbye","خدا"],
            "thanks": ["thank","شکریہ"],
        }
        for intent, keywords in fallback_map.items():
            if any(kw in text_lower for kw in keywords):
                return intent
        return "coping_strategies"

    def get_response(self, intent_tag):
        if not self.intents_data:
            self.load_intents()
        for intent in self.intents_data["intents"]:
            if intent["tag"] == intent_tag:
                return random.choice(intent["responses"])
        return "I'm here with you. Would you like to share more about how you're feeling? 💙"

    def save(self, path="model/chatbot_model.pkl"):
        os.makedirs(os.path.dirname(path), exist_ok=True)
        with open(path, "wb") as f:
            pickle.dump({"model":self.model,"label_encoder":self.label_encoder,"intents_data":self.intents_data}, f)
        print(f"💾 Model saved to {path}")

    def load(self, path="model/chatbot_model.pkl"):
        with open(path, "rb") as f:
            data = pickle.load(f)
        self.model = data["model"]
        self.label_encoder = data["label_encoder"]
        self.intents_data = data["intents_data"]
        print("✅ Model loaded!")
'''

with open('/content/chatbot/model.py', 'w') as f:
    f.write(model_code.strip())
print("✅ model.py created!")
"""

# ══════════════════════════════════════════════════════════════════
# CELL 6 — Write utils.py
# ══════════════════════════════════════════════════════════════════
"""
utils_code = '''
import re, json, datetime
from typing import List, Dict, Optional

CRISIS_TRIGGERS = [
    r"\\b(kill|hurt|harm)\\s*(myself|me)\\b",
    r"\\bsuicid(e|al)\\b",
    r"\\bnobody (would|will) miss me\\b",
    r"\\bdon.t want to live\\b",
    r"\\bwish i (was|were) dead\\b",
]

def contains_crisis_language(text):
    text_lower = text.lower()
    return any(re.search(p, text_lower) for p in CRISIS_TRIGGERS)

def validate_input(text):
    if not text or not text.strip():
        return {"valid": False, "sanitized": "", "warning": "empty"}
    sanitized = re.sub(r"<[^>]+>", "", text)
    sanitized = " ".join(sanitized.split())
    if len(sanitized) > 1000:
        sanitized = sanitized[:1000]
    return {"valid": True, "sanitized": sanitized, "warning": None}

def detect_language(text):
    import re
    urdu_chars = len(re.findall(r"[\\u0600-\\u06FF]", text))
    return "urdu" if urdu_chars > len(text) * 0.2 else "english"

EMOTION_EMOJIS = {
    "sad":"💙","anxious":"🌿","stressed":"🌱","angry":"🔥",
    "happy":"🌟","distressed":"💙","lonely":"💙","neutral":"✨"
}

def get_emotion_emoji(emotion):
    return EMOTION_EMOJIS.get(emotion, "💙")

class ConversationSession:
    def __init__(self, session_id):
        self.session_id = session_id
        self.created_at = datetime.datetime.utcnow().isoformat()
        self.history = []
        self.emotion_history = []
        self.turn_count = 0

    def add_message(self, role, content, emotion=None, intent=None, confidence=None):
        entry = {"id":self.turn_count,"role":role,"content":content,
                 "timestamp":datetime.datetime.utcnow().isoformat()}
        if emotion: entry["emotion"] = emotion
        if intent: entry["intent"] = intent
        if confidence is not None: entry["confidence"] = confidence
        self.history.append(entry)
        if emotion and role == "user":
            self.emotion_history.append(emotion)
        self.turn_count += 1

    def get_history(self): return self.history
    def get_last_emotion(self): return self.emotion_history[-1] if self.emotion_history else None

    def export_json(self):
        return json.dumps({"session_id":self.session_id,"history":self.history}, ensure_ascii=False, indent=2)

    def export_txt(self):
        lines = [f"Serene Chat Export — {self.created_at}", "="*50, ""]
        for msg in self.history:
            speaker = "You" if msg["role"]=="user" else "Serene"
            ts = msg["timestamp"][11:16]
            lines.append(f"[{ts}] {speaker}: {msg['content']}")
        return "\\n".join(lines)

class SessionStore:
    def __init__(self): self._sessions = {}
    def get_or_create(self, sid):
        if sid not in self._sessions:
            self._sessions[sid] = ConversationSession(sid)
        return self._sessions[sid]
    def get(self, sid): return self._sessions.get(sid)
    def delete(self, sid): self._sessions.pop(sid, None)
    def count(self): return len(self._sessions)
'''

with open('/content/chatbot/utils.py', 'w') as f:
    f.write(utils_code.strip())
print("✅ utils.py created!")
"""

# ══════════════════════════════════════════════════════════════════
# CELL 7 — Write app.py (Flask backend)
# ══════════════════════════════════════════════════════════════════
"""
app_code = '''
import os, sys, uuid, traceback
from flask import Flask, request, jsonify, render_template
sys.path.insert(0, "/content/chatbot")
from model import IntentClassifier, EmotionDetector
from utils import validate_input, contains_crisis_language, SessionStore, get_emotion_emoji, detect_language

app = Flask(__name__, template_folder="templates", static_folder="static")
app.secret_key = "serene-2024"

MODEL_PATH = "/content/chatbot/model/chatbot_model.pkl"
classifier = IntentClassifier("/content/chatbot/intents.json")
emotion_detector = EmotionDetector()
session_store = SessionStore()

def load_model():
    if os.path.exists(MODEL_PATH):
        try: classifier.load(MODEL_PATH); return
        except: pass
    classifier.load_intents()
    classifier.train()
    classifier.save(MODEL_PATH)

@app.route("/")
def index():
    return render_template("index.html")

@app.route("/health")
def health():
    return jsonify({"status":"ok","model":"loaded" if classifier.model else "not loaded"})

@app.route("/chat", methods=["POST"])
def chat():
    try:
        data = request.get_json(force=True) or {}
        raw_message = data.get("message","")
        session_id = data.get("session_id") or str(uuid.uuid4())
        validation = validate_input(raw_message)
        if not validation["valid"]:
            return jsonify({"response":"Please type something — I'm here to listen. 💙",
                            "emotion":"neutral","intent":"fallback","confidence":0.0,
                            "session_id":session_id,"emoji":"💙"})
        message = validation["sanitized"]
        if contains_crisis_language(message):
            session = session_store.get_or_create(session_id)
            crisis_response = ("I'm really glad you told me this, and I take what you're saying seriously. "
                "What you're feeling right now is extremely painful, and it makes sense you want the pain to stop — "
                "but I don't want you to be hurt. 💙\\n\\nPlease reach out to someone you trust right now — "
                "a family member, a close friend, or a counselor. You deserve real human support. "
                "You matter more than you know.\\n\\nIs there someone close to you that you feel safe with?")
            session.add_message("user",message,emotion="distressed",intent="self_harm_risk",confidence=1.0)
            session.add_message("bot",crisis_response,emotion="distressed")
            return jsonify({"response":crisis_response,"emotion":"distressed","intent":"self_harm_risk",
                            "confidence":1.0,"session_id":session_id,"emoji":"💙","crisis":True})
        emotion_result = emotion_detector.detect(message)
        emotion = emotion_result["emotion"]
        intent_result = classifier.predict(message)
        intent = intent_result["intent"]
        confidence = intent_result["confidence"]
        bot_response = classifier.get_response(intent)
        session = session_store.get_or_create(session_id)
        last_emotion = session.get_last_emotion()
        if last_emotion in {"sad","anxious","stressed","angry"} and emotion in {"happy","neutral"} and intent not in ("greeting","goodbye"):
            bot_response = "I'm really glad to hear you're feeling a bit better. 🌟 " + bot_response
        session.add_message("user",message,emotion=emotion,intent=intent,confidence=confidence)
        session.add_message("bot",bot_response,emotion=emotion)
        return jsonify({"response":bot_response,"emotion":emotion,"intent":intent,
                        "confidence":round(confidence,2),"session_id":session_id,
                        "emoji":get_emotion_emoji(emotion),"language":detect_language(message),"crisis":False})
    except Exception as e:
        traceback.print_exc()
        return jsonify({"response":"I'm having a small technical moment. Please try again — I'm still here for you. 💙",
                        "emotion":"neutral","intent":"error","confidence":0.0,
                        "session_id":data.get("session_id",""),"emoji":"💙","crisis":False}), 200

@app.route("/history")
def history():
    session_id = request.args.get("session_id","")
    session = session_store.get(session_id)
    if not session: return jsonify({"history":[],"session_id":session_id})
    return jsonify({"history":session.get_history(),"session_id":session_id})

@app.route("/export", methods=["POST"])
def export_chat():
    data = request.get_json(force=True) or {}
    session_id = data.get("session_id","")
    fmt = data.get("format","json")
    session = session_store.get(session_id)
    if not session: return jsonify({"error":"Session not found"}), 404
    if fmt == "txt":
        return jsonify({"content":session.export_txt(),"filename":f"serene_{session_id[:8]}.txt","format":"txt"})
    return jsonify({"content":session.export_json(),"filename":f"serene_{session_id[:8]}.json","format":"json"})

@app.route("/clear", methods=["POST"])
def clear_session():
    data = request.get_json(force=True) or {}
    session_store.delete(data.get("session_id",""))
    return jsonify({"cleared":True})

if __name__ == "__main__":
    load_model()
    print("\\n🌿 Serene is running!")
    app.run(host="0.0.0.0", port=5000, debug=False)
'''

with open('/content/chatbot/app.py', 'w') as f:
    f.write(app_code.strip())
print("✅ app.py created!")
"""

# ══════════════════════════════════════════════════════════════════
# CELL 8 — Train the AI model
# ══════════════════════════════════════════════════════════════════
"""
import sys
sys.path.insert(0, '/content/chatbot')
from model import IntentClassifier

print("🔄 Training the AI model...")
classifier = IntentClassifier('/content/chatbot/intents.json')
classifier.load_intents()
classifier.train()
classifier.save('/content/chatbot/model/chatbot_model.pkl')
print("✅ Model trained and saved!")
print("📁 Model file:", os.path.exists('/content/chatbot/model/chatbot_model.pkl'))
"""

# ══════════════════════════════════════════════════════════════════
# CELL 9 — Add your ngrok authtoken
# (Sign up FREE at https://ngrok.com → Dashboard → Authtoken)
# ══════════════════════════════════════════════════════════════════
"""
!ngrok authtoken PASTE_YOUR_FREE_TOKEN_HERE
"""

# ══════════════════════════════════════════════════════════════════
# CELL 10 — LAUNCH YOUR WEBSITE! 🚀
# ══════════════════════════════════════════════════════════════════
"""
from pyngrok import ngrok
import subprocess
import time
import os

# Make sure we're in the right directory
os.chdir('/content/chatbot')

# Kill any existing Flask processes
os.system("pkill -f 'python app.py' 2>/dev/null || true")
time.sleep(1)

# Start Flask app in background
proc = subprocess.Popen(
    ['python', '/content/chatbot/app.py'],
    stdout=subprocess.PIPE,
    stderr=subprocess.STDOUT
)

# Wait for Flask to start
time.sleep(4)

# Check if it started
if proc.poll() is None:
    print("✅ Flask server is running!")
else:
    print("❌ Flask failed to start. Check errors below:")
    out, _ = proc.communicate()
    print(out.decode())

# Create public URL tunnel
try:
    # Kill existing ngrok tunnels
    ngrok.kill()
    time.sleep(1)
    public_url = ngrok.connect(5000)
    print()
    print("=" * 55)
    print(f"  🌿 SERENE IS LIVE!")
    print(f"  🔗 Website URL: {public_url}")
    print("=" * 55)
    print()
    print("  ✅ Open this URL in any browser")
    print("  ✅ Share with anyone — works on phone too!")
    print("  ✅ Keep this Colab tab open while using")
    print()
except Exception as e:
    print(f"❌ ngrok error: {e}")
    print("Make sure you added your ngrok token in Cell 9")
"""

# ══════════════════════════════════════════════════════════════════
# CELL 11 (OPTIONAL) — Save model to Google Drive
# Run this to save your trained model so you don't have to
# retrain every time you open Colab
# ══════════════════════════════════════════════════════════════════
"""
from google.colab import drive
drive.mount('/content/drive')

import shutil
shutil.copytree(
    '/content/chatbot',
    '/content/drive/MyDrive/SereneChatbot',
    dirs_exist_ok=True
)
print("✅ Project saved to Google Drive!")
print("Next time, load from Drive instead of recreating files.")
"""

# ══════════════════════════════════════════════════════════════════
# CELL 12 (OPTIONAL) — Test the chatbot directly in Colab
# ══════════════════════════════════════════════════════════════════
"""
import sys
sys.path.insert(0, '/content/chatbot')
from model import IntentClassifier, EmotionDetector
from utils import contains_crisis_language

classifier = IntentClassifier('/content/chatbot/intents.json')
classifier.load('/content/chatbot/model/chatbot_model.pkl')
detector = EmotionDetector()

test_inputs = [
    "I feel so sad and empty today",
    "I'm very anxious about my exams",
    "I'm extremely stressed about work",
    "I'm so angry at everything",
    "Hello! How are you?",
    "I feel really lonely",
    "Help me calm down please",
    "میں بہت اداس ہوں",
]

print("🧪 Testing Serene chatbot:\n")
print(f"{'Input':<40} {'Intent':<22} {'Emotion':<12} {'Conf'}")
print("-" * 82)
for text in test_inputs:
    intent_r = classifier.predict(text)
    emotion_r = detector.detect(text)
    print(f"{text:<40} {intent_r['intent']:<22} {emotion_r['emotion']:<12} {intent_r['confidence']:.0%}")
"""
