import re
import string
from sklearn.model_selection import train_test_split
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.svm import LinearSVC
from sklearn.calibration import CalibratedClassifierCV
from sklearn.metrics import accuracy_score
from intent_based_chatbot.data import intent_data, intent_responses

#Preprocess user input text for better matching
def preprocess_text(text: str) -> str:
    text = text.lower()
    text = text.replace(" u ", " you ")
    text = text.replace(" pls ", " please ")
    text = text.translate(str.maketrans("", "", string.punctuation))
    text = re.sub(r"\s+", " ", text).strip()
    return text


#Train the intent classification model
def train_model():
    texts, labels = [], []

    for intent, sentences in intent_data.items():
        for s in sentences:
            texts.append(preprocess_text(s))
            labels.append(intent)

    vectorizer = TfidfVectorizer(
        analyzer="char_wb",
        ngram_range=(3, 5),
        sublinear_tf=True
    )

    X = vectorizer.fit_transform(texts)

    X_train, X_test, y_train, y_test = train_test_split(
        X, labels, test_size=0.2, random_state=52, stratify=labels
    )

    base_model = LinearSVC()
    model = CalibratedClassifierCV(base_model)
    model.fit(X_train, y_train)

    acc = accuracy_score(y_test, model.predict(X_test)) * 100
    print(f"✓ Model trained | Accuracy: {acc:.2f}%")

    return model, vectorizer


MODEL, VECTORIZER = train_model()

# Predict intent from user text with confidence scoring
def predict_intent(user_text: str, threshold: float = 0.45):
    processed = preprocess_text(user_text)
    print(f"Processed text: {processed}")
    vector = VECTORIZER.transform([processed])

    probs = MODEL.predict_proba(vector)[0]
    confidence = max(probs)
    intent = MODEL.predict(vector)[0]

    if confidence < threshold:
        return {
            "intent": None,
            "confidence": round(confidence, 2),
            "response": "Sorry, I didn't understand that. Can you rephrase?"
        }

    return {
        "intent": intent,
        "confidence": round(confidence, 2),
        "response": intent_responses[intent]
    }


# if __name__ == "__main__":
    
#     while True:
#         user_input = input("You: ")
#         if user_input.lower() in {"exit", "quit"}:
#             break

#         result = predict_intent(user_input)
