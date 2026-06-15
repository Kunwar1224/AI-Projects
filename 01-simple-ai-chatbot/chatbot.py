import json
import numpy as np
import nltk
from nltk.stem import WordNetLemmatizer
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.naive_bayes import MultinomialNB
import random
import pickle
import os

nltk.download('punkt', quiet=True)
nltk.download('wordnet', quiet=True)
nltk.download('punkt_tab', quiet=True)

lemmatizer = WordNetLemmatizer()

class SimpleChatbot:
    def __init__(self):
        self.intents = []
        self.model = None
        self.vectorizer = TfidfVectorizer()
        self.classes = []
        
    def load_intents(self, intents_file):
        with open(intents_file, 'r', encoding='utf-8') as f:
            self.intents = json.load(f)['intents']
    
    def preprocess_text(self, text):
        words = nltk.word_tokenize(text.lower())
        words = [lemmatizer.lemmatize(w) for w in words if w.isalnum()]
        return ' '.join(words)
    
    def train_model(self):
        training_sentences = []
        training_labels = []
        
        for intent in self.intents:
            for pattern in intent['patterns']:
                processed = self.preprocess_text(pattern)
                training_sentences.append(processed)
                training_labels.append(intent['tag'])
        
        X = self.vectorizer.fit_transform(training_sentences)
        y = np.array(training_labels)
        
        self.model = MultinomialNB()
        self.model.fit(X, y)
        
        self.classes = list(set(training_labels))
        
        print(f"Model trained with {len(training_sentences)} samples!")
        return True
    
    def get_response(self, user_input):
        processed = self.preprocess_text(user_input)
        X = self.vectorizer.transform([processed])
        
        predicted_tag = self.model.predict(X)[0]
        
        for intent in self.intents:
            if intent['tag'] == predicted_tag:
                return random.choice(intent['responses'])
        
        return "Sorry, ye mujhe nahi aata. Sawal dobara poochho!"
    
    def save_model(self, filepath='chatbot_model.pkl'):
        model_data = {
            'model': self.model,
            'vectorizer': self.vectorizer,
            'classes': self.classes
        }
        with open(filepath, 'wb') as f:
            pickle.dump(model_data, f)
    
    def load_model(self, filepath='chatbot_model.pkl'):
        with open(filepath, 'rb') as f:
            model_data = pickle.load(f)
        self.model = model_data['model']
        self.vectorizer = model_data['vectorizer']
        self.classes = model_data['classes']

def train_or_load():
    model_path = 'chatbot_model.pkl'
    intents_path = 'intents.json'
    
    chatbot = SimpleChatbot()
    
    need_train = False
    
    if not os.path.exists(model_path):
        need_train = True
        print("No model found. Training new model...")
    else:
        model_time = os.path.getmtime(model_path)
        intents_time = os.path.getmtime(intents_path)
        if intents_time > model_time:
            need_train = True
            print("Intents updated. Retraining...")
    
    if need_train:
        chatbot.load_intents(intents_path)
        chatbot.train_model()
        chatbot.save_model(model_path)
        print("Model trained and saved!")
    else:
        chatbot.load_model(model_path)
        print("Model loaded from file!")
    
    return chatbot

def main():
    chatbot = train_or_load()
    
    print("\n" + "="*50)
    print("AI CHATBOT - Type 'quit' to exit")
    print("="*50)
    
    while True:
        user_input = input("\nYou: ").strip()
        
        if user_input.lower() in ['quit', 'exit', 'bye']:
            print("Chatbot: Alvida! Phir milte hain!")
            break
        
        if not user_input:
            continue
        
        response = chatbot.get_response(user_input)
        print(f"Chatbot: {response}")

if __name__ == "__main__":
    main()
