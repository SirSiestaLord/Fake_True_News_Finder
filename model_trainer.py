import pandas as pd
import re
import pickle
from sklearn.model_selection import train_test_split
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, classification_report


def clean_text(text):
    """Metni küçük harfe çevirir, noktalama ve sayıları temizler."""
    text = str(text).lower()
    text = re.sub(r'[^\w\s]', '', text)
    return text


def train_with_files(true_path, fake_path):
    df_true = pd.read_csv(true_path)
    df_fake = pd.read_csv(fake_path)
    df_true['label'] = 0
    df_fake['label'] = 1
    df = pd.concat([df_true, df_fake], axis=0).reset_index(drop=True)
    df['text'] = df['text'].apply(clean_text)
    X = df['text']
    y = df['label']
    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)
    tfidf = TfidfVectorizer(stop_words='english', max_df=0.7)
    X_train_tfidf = tfidf.fit_transform(X_train)
    X_test_tfidf = tfidf.transform(X_test)
    model = LogisticRegression()
    model.fit(X_train_tfidf, y_train)
    predictions = model.predict(X_test_tfidf)
    print(f"Başarı Oranı (Accuracy): {accuracy_score(y_test, predictions)}")
    print(classification_report(y_test, predictions))
    with open('model.pkl', 'wb') as f:
        pickle.dump(model, f)
    with open('tfidf.pkl', 'wb') as f:
        pickle.dump(tfidf, f)
    print("Model ve Vektörizatör başarıyla kaydedildi.")
train_with_files('True.csv', 'Fake.csv')