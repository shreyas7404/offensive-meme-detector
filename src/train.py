import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import classification_report, accuracy_score
import joblib

# Load preprocessed data
manifest = pd.read_csv("features/manifest.csv")
image_feats = np.load("features/image_features.npz")["features"]

# Text features (TF-IDF on OCR text)
vectorizer = TfidfVectorizer(max_features=5000)
text_feats = vectorizer.fit_transform(manifest["ocr_text"].fillna(""))

# Combine image + text features
X = np.hstack([image_feats, text_feats.toarray()])
y = manifest["label"].values

# Train-test split
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42, stratify=y
)

# Train classifier
clf = LogisticRegression(max_iter=500)
clf.fit(X_train, y_train)

# Evaluate
pred = clf.predict(X_test)
print("Accuracy:", accuracy_score(y_test, pred))
print(classification_report(y_test, pred))

# Save model + TF-IDF
joblib.dump(clf, "model.pkl")
joblib.dump(vectorizer, "vectorizer.pkl")

print("Training complete! Model saved.")
