import re
import pickle
import nltk
from nltk.tokenize import word_tokenize
from nltk.corpus import stopwords
from nltk.stem import WordNetLemmatizer
from flask import Flask, request, jsonify, render_template

# Download NLTK data
nltk.download("punkt")
nltk.download("stopwords")
nltk.download("wordnet")

# Load trained model and vectorizer
with open("model.pickle", "rb") as model_file:
    model = pickle.load(model_file)

with open("vectorizer.pickle", "rb") as vec_file:
    vectorizer = pickle.load(vec_file)

# Text Preprocessing Function
def preprocess_text(text):
    text = re.sub(r'http\S+', '', text)  # Remove URLs
    text = re.sub(r'@\w+', '', text)  # Remove mentions
    text = re.sub(r'[^a-zA-Z\s]', '', text)  # Remove punctuation and numbers
    text = text.lower().strip()  # Convert to lowercase

    # Tokenization
    tokens = word_tokenize(text)

    # Stopwords
    stop = set(stopwords.words('english'))
    negation_words = {"not", "no", "never", "n't", "don’t", "isn’t", "miss"}
    tokens = [word for word in tokens if word not in stop or word in negation_words]

    # Handle special words
    if "miss" in tokens and ("love" in tokens or "favorite" in tokens or "need" in tokens):
        tokens.remove("miss")  # Remove if used in a positive context

    # Lemmatization
    lemmatizer = WordNetLemmatizer()
    tokens = [lemmatizer.lemmatize(word) for word in tokens]

    return " ".join(tokens)

# Flask App
app = Flask(__name__)

@app.route("/")
def home():
    return render_template("index.html")

@app.route("/predict", methods=["POST"])
def predict():
    try:
        data = request.form.get("message", "")

        if not data:
            return jsonify({"error": "No message provided"}), 400

        processed_text = preprocess_text(data)
        print(f"Processed text: {processed_text}")  # Debugging

        vectorized_text = vectorizer.transform([processed_text]).toarray()
        prediction = model.predict(vectorized_text)[0]

        sentiment_mapping = {1: "positive", -1: "negative", 0: "neutral"}
        sentiment = sentiment_mapping.get(prediction, "neutral")

        return render_template("predict.html", sentiment=sentiment)

    except Exception as e:
        print(f"❌ Error: {str(e)}")
        return jsonify({"error": "Something went wrong!"})

if __name__ == "__main__":
    app.run(host="0.0.0.0", port=3000, debug=True)