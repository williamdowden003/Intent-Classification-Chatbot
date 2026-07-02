
# Intent Classification Chatbot

Developer: WILLIAM DOWDEN
Affiliation: Idaho State University — Pocatello, ID

## Files
- train.py: trains the classifier and saves intent_model.joblib
- main.py: loads the trained model and runs the chatbot
- requirements.txt: dependencies

## Methodology
1. Collect labeled utterances.
2. Convert text to TF-IDF vectors.
3. Train Logistic Regression classifier.
4. Save trained model with joblib.
5. Load model for inference and map intents to responses.

## Usage
pip install -r requirements.txt
python train.py
python main.py
