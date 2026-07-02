
import joblib
from sklearn.pipeline import Pipeline
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression

samples = [
("hello","greeting"),("hi","greeting"),("good morning","greeting"),
("bye","goodbye"),("see you","goodbye"),("farewell","goodbye"),
("what time do you open","hours"),("opening hours","hours"),
("where are you located","location"),("address please","location"),
("contact support","contact"),("phone number","contact"),
("reset password","support"),("technical problem","support"),
("thanks","thanks"),("thank you","thanks")
]

X=[s for s,_ in samples]
y=[i for _,i in samples]

model=Pipeline([
    ("tfidf",TfidfVectorizer()),
    ("clf",LogisticRegression(max_iter=1000))
])
model.fit(X,y)
joblib.dump(model,"intent_model.joblib")
print("Model saved.")
