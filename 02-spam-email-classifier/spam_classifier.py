import pandas as pd
import numpy as np
import nltk
import re
import pickle
import os
from nltk.stem import WordNetLemmatizer
from nltk.corpus import stopwords
from sklearn.model_selection import train_test_split
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.naive_bayes import MultinomialNB
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix
from sklearn.pipeline import Pipeline

nltk.download('stopwords', quiet=True)
nltk.download('wordnet', quiet=True)
nltk.download('punkt', quiet=True)
nltk.download('punkt_tab', quiet=True)

lemmatizer = WordNetLemmatizer()

class SpamClassifier:
    def __init__(self):
        self.model = None
        self.vectorizer = None
        self.pipeline = None
        self.accuracy = 0
        
    def preprocess_text(self, text):
        text = text.lower()
        text = re.sub(r'[^a-zA-Z\s]', '', text)
        text = re.sub(r'\s+', ' ', text).strip()
        words = text.split()
        words = [lemmatizer.lemmatize(w) for w in words if w not in stopwords.words('english') and len(w) > 2]
        return ' '.join(words)
    
    def load_data(self, filepath):
        df = pd.read_csv(filepath)
        df['processed'] = df['message'].apply(self.preprocess_text)
        return df
    
    def train(self, df):
        X = df['processed']
        y = df['label']
        
        X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)
        
        self.pipeline = Pipeline([
            ('tfidf', TfidfVectorizer(max_features=5000, ngram_range=(1, 2))),
            ('classifier', MultinomialNB(alpha=0.1))
        ])
        
        self.pipeline.fit(X_train, y_train)
        
        y_pred = self.pipeline.predict(X_test)
        self.accuracy = accuracy_score(y_test, y_pred)
        
        print(f"\nModel Training Complete!")
        print(f"Accuracy: {self.accuracy * 100:.2f}%")
        print(f"\nClassification Report:")
        print(classification_report(y_test, y_pred))
        
        return self.pipeline
    
    def predict(self, text):
        processed = self.preprocess_text(text)
        prediction = self.pipeline.predict([processed])[0]
        probabilities = self.pipeline.predict_proba([processed])[0]
        
        spam_prob = probabilities[1] if self.pipeline.classes_[1] == 'spam' else probabilities[0]
        
        return {
            'text': text,
            'prediction': prediction,
            'confidence': max(probabilities) * 100,
            'spam_probability': spam_prob * 100
        }
    
    def save_model(self, filepath='spam_model.pkl'):
        model_data = {
            'pipeline': self.pipeline,
            'accuracy': self.accuracy
        }
        with open(filepath, 'wb') as f:
            pickle.dump(model_data, f)
        print(f"Model saved to {filepath}")
    
    def load_model(self, filepath='spam_model.pkl'):
        with open(filepath, 'rb') as f:
            model_data = pickle.load(f)
        self.pipeline = model_data['pipeline']
        self.accuracy = model_data['accuracy']
        print(f"Model loaded from {filepath}")

def train_or_load():
    model_path = 'spam_model.pkl'
    data_path = 'spam_dataset.csv'
    
    classifier = SpamClassifier()
    
    need_train = False
    
    if not os.path.exists(model_path):
        need_train = True
        print("No model found. Training new model...")
    else:
        if os.path.exists(data_path):
            model_time = os.path.getmtime(model_path)
            data_time = os.path.getmtime(data_path)
            if data_time > model_time:
                need_train = True
                print("Data updated. Retraining...")
    
    if need_train:
        df = classifier.load_data(data_path)
        classifier.train(df)
        classifier.save_model(model_path)
        print("Model trained and saved!")
    else:
        classifier.load_model(model_path)
        print("Model loaded from file!")
    
    return classifier

def main():
    classifier = train_or_load()
    
    print("\n" + "="*50)
    print("SPAM EMAIL CLASSIFIER")
    print("="*50)
    print("Type your message to check if it's SPAM or HAM")
    print("Type 'quit' to exit")
    print("="*50)
    
    while True:
        user_input = input("\nEnter message: ").strip()
        
        if user_input.lower() in ['quit', 'exit']:
            print("Goodbye!")
            break
        
        if not user_input:
            continue
        
        result = classifier.predict(user_input)
        
        emoji = "🚫" if result['prediction'] == 'spam' else "✅"
        print(f"\n{emoji} Result: {result['prediction'].upper()}")
        print(f"   Confidence: {result['confidence']:.2f}%")
        print(f"   Spam Probability: {result['spam_probability']:.2f}%")

if __name__ == "__main__":
    main()
