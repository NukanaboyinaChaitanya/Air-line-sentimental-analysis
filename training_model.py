import pandas as pd
import nltk
import re
import pickle
from nltk.tokenize import word_tokenize
from nltk.corpus import stopwords
from nltk.stem import WordNetLemmatizer
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score, classification_report

# Download necessary NLTK data
nltk.download('punkt')
nltk.download('stopwords')
nltk.download('wordnet')

# Load dataset
df = pd.read_csv('tweets.csv')

# Replace sentiment labels with numerical values
sentiment_mapping = {"positive": 1, "negative": -1, "neutral": 0}
df['airline_sentiment'] = df['airline_sentiment'].map(sentiment_mapping)

# Print class distribution
print("Sentiment distribution:\n", df['airline_sentiment'].value_counts())

# Function for text preprocessing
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

# Preprocess all tweets
df["processed_text"] = df["text"].apply(preprocess_text)

# Feature Extraction using TF-IDF (bigrams included)
vectorizer = TfidfVectorizer(max_features=5000, ngram_range=(1,2))
X = vectorizer.fit_transform(df["processed_text"]).toarray()
y = df["airline_sentiment"]

# Save the vectorizer
with open("vectorizer.pickle", "wb") as vcfile:
    pickle.dump(vectorizer, vcfile)

# Split dataset
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

# Train **Random Forest Classifier**
model = RandomForestClassifier(n_estimators=200, random_state=42)
model.fit(X_train, y_train)

# Evaluate model
y_pred = model.predict(X_test)
accuracy = accuracy_score(y_test, y_pred)

print("Accuracy:", accuracy)
print(classification_report(y_test, y_pred))

# Save model if accuracy is above 70%
if accuracy > 0.70:
    with open("model.pickle", "wb") as model_file:
        pickle.dump(model, model_file)
    print("✅ Model saved successfully!")
else:
    print("⚠️ Model needs retraining! Accuracy too low.")
