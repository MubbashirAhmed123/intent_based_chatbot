from fastapi import FastAPI
from intent_based_chatbot.model import predict_intent
app = FastAPI()

@app.get("/")
async def root():
    return {"message": "Intent Based Chatbot API"}

@app.get("/predict_intent/")
async def predict(text: str):
    res= predict_intent(text)
    print(f"Predicted Intent: {res['intent']}, Confidence: {res['confidence']}")
    return res

