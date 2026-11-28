
import pandas as pd
import os
import joblib

from sklearn.model_selection import train_test_split
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline
from sklearn.metrics import accuracy_score, classification_report

# Dataset load karna
data = pd.read_csv("dataset/fake_job_postings.csv")

# Job ki important details ko ek saath jodna
text_columns = [
    "title",
    "company_profile",
    "description",
    "requirements",
    "benefits"
]

for column in text_columns:
    data[column] = data[column].fillna("")

data["job_text"] = data[text_columns].agg(" ".join, axis=1)

# Input aur output alag karna
X = data["job_text"]
y = data["fraudulent"]

# Training aur testing data banana
X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.2,
    random_state=42,
    stratify=y
)

# AI model banana
model = Pipeline([
    ("tfidf", TfidfVectorizer(stop_words="english", max_features=5000)),
    ("classifier", LogisticRegression(max_iter=1000))
])

# Model ko train karna
model.fit(X_train, y_train)

# Model ka result check karna
predictions = model.predict(X_test)

print("Model Accuracy:", accuracy_score(y_test, predictions))
print("\nClassification Report:")
print(classification_report(y_test, predictions))

# Trained model save karna
os.makedirs("models", exist_ok=True)
joblib.dump(model, "models/fake_job_model.pkl")

print("\nModel successfully saved!")
