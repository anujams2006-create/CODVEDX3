import pandas as pd
import string
import pickle
import nltk

from nltk.corpus import stopwords
from sklearn.model_selection import train_test_split
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score

# Download stopwords (only first time)
nltk.download('stopwords')

# Load dataset
data = pd.read_csv("news.csv")

# Keep only required columns
data = data[['text', 'label']]

# Convert labels to numbers
# REAL = 1, FAKE = 0
data['label'] = data['label'].map({
    'REAL': 1,
    'FAKE': 0
})

# Text preprocessing function
def preprocess(text):
    text = str(text).lower()

    # Remove punctuation
    text = text.translate(str.maketrans('', '', string.punctuation))

    # Remove stopwords
    words = text.split()
    words = [word for word in words if word not in stopwords.words('english')]

    return " ".join(words)

# Apply preprocessing
data['text'] = data['text'].apply(preprocess)

# Features and labels
X = data['text']
y = data['label']

# TF-IDF Vectorization
vectorizer = TfidfVectorizer(max_features=5000)

X = vectorizer.fit_transform(X)

# Split dataset
X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.2,
    random_state=42
)

# Train model
model = LogisticRegression()

model.fit(X_train, y_train)

# Predict
predictions = model.predict(X_test)

# Accuracy
accuracy = accuracy_score(y_test, predictions)

print(f"Model Accuracy: {accuracy*100:.2f}%")

# Save model
with open("fake_news_model.pkl", "wb") as file:
    pickle.dump(model, file)

# Save vectorizer
with open("vectorizer.pkl", "wb") as file:
    pickle.dump(vectorizer, file)

print("Model saved successfully!")
print("Vectorizer saved successfully!")