from flask import Flask, render_template, request
import pickle
import re

app = Flask(__name__)
model = pickle.load(open('model.pkl', 'rb'))
tfidf = pickle.load(open('tfidf.pkl', 'rb'))


def preprocess(text):
    text = text.lower()
    text = re.sub(r'[^\w\s]', '', text)
    return text


@app.route('/')
def home():
    return render_template('index.html')


@app.route('/predict', methods=['POST'])
def predict():
    if request.method == 'POST':
        message = request.form['message']
        cleaned_msg = preprocess(message)
        data = [cleaned_msg]
        vect = tfidf.transform(data).toarray()
        prediction = model.predict(vect)
        result = "FAKE NEWS" if prediction[0] == 1 else "REAL NEWS"
        return render_template('index.html', prediction=result, original_text=message)


if __name__ == '__main__':
    app.run(debug=True)