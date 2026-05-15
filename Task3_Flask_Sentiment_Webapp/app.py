from flask import Flask, render_template, request
from tensorflow.keras.models import load_model
from tensorflow.keras.datasets import imdb
from tensorflow.keras.preprocessing.sequence import pad_sequences

app = Flask(__name__)

# Load trained model
model = load_model("sentiment_model.keras")

# Settings
max_length = 200
word_index = imdb.get_word_index()

# Convert text into numerical format
def encode_text(text):
    tokens = text.lower().split()
    encoded = []

    for word in tokens:
        if word in word_index:
            encoded.append(word_index[word] + 3)
        else:
            encoded.append(2)

    return encoded

# Predict sentiment
def predict_sentiment(text):
    encoded = encode_text(text)
    padded = pad_sequences([encoded], maxlen=max_length)

    prediction = model.predict(padded)[0][0]

    if prediction > 0.5:
        return "Positive 😊"
    else:
        return "Negative 😞"

# Home page
@app.route("/", methods=["GET", "POST"])
def home():
    prediction = None

    if request.method == "POST":
        review = request.form["review"]
        prediction = predict_sentiment(review)

    return render_template("index.html", prediction=prediction)

# Run application
if __name__ == "__main__":
    app.run(debug=True)