# Intent-Based Chatbot 🤖

ML-powered chatbot that classifies user queries into predefined intents using TF-IDF and SVM.

## Features

- 5 intent categories (greeting, services, hours, contact, goodbye)
- Character n-gram matching (handles typos)
- Confidence-based predictions
- Graceful fallback for uncertain queries

## Installation

```bash
pip install scikit-learn numpy
```

## Tech Stack

- **TF-IDF Vectorizer** - Character n-grams (3-5)
- **LinearSVC** - Classification
- **CalibratedClassifierCV** - Probability calibration

## Limitations

⚠️ **POC Project** - Not production-ready

- Only ~10 examples per intent (need 100+)
- No conversation context/memory
- Static responses only
- Model retrains on every import

## Future Improvements

- [ ] Add model persistence (pickle)
- [ ] Collect more training data
- [ ] Implement conversation context
- [ ] Scale to 20+ intents

## Clone
- git clone https://github.com/MubbashirAhmed123/intent_based_chatbot
