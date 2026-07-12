from flask import Flask, render_template, request
import pickle
import string
import nltk

from nltk.corpus import stopwords

# Download stopwords (first time only)
nltk.download('stopwords')

app = Flask(__name__)

# Load trained model
model = pickle.load(open("fake_news_model.pkl", "rb"))

# Load TF-IDF vectorizer
vectorizer = pickle.load(open("vectorizer.pkl", "rb"))

def preprocess(text):
    text = text.lower()

    text = text.translate(
        str.maketrans('', '', string.punctuation)
    )

    words = text.split()

    words = [
        word
        for word in words
        if word not in stopwords.words("english")
    ]

    return " ".join(words)

@app.route("/")
def home():
    return render_template("index.html")

@app.route("/about")
def about():
    return render_template("about.html")

@app.route("/predict", methods=["POST"])
def predict():

    news = request.form["news"]

    cleaned = preprocess(news)

    vector = vectorizer.transform([cleaned])

    prediction = model.predict(vector)[0]

    confidence = model.predict_proba(vector).max() * 100

    if prediction == 1:
        result = "Real News"
    else:
        result = "Fake News"

    return render_template(
        "result.html",
        result=result,
        confidence=round(confidence, 2),
        news=news
    )

if __name__ == "__main__":
    app.run(debug=True)