# 🤖 Simple AI Chatbot

A simple AI chatbot built with Python, NLTK, and Machine Learning. The chatbot uses NLP (Natural Processing Language) to understand user queries and respond appropriately.

## 📸 Demo

![Chatbot Demo](demo.png)

## 🚀 Features

- Natural Language Processing (NLP)
- Intent classification using Naive Bayes
- Beautiful web interface with Flask
- Real-time chat functionality
- Easy to train and customize

## 🛠️ Installation

### Prerequisites
- Python 3.8 or higher
- pip

### Steps

1. **Clone the repository**
```bash
git clone https://github.com/yourusername/AI-Projects.git
cd AI-Projects/01-simple-ai-chatbot
```

2. **Install dependencies**
```bash
pip install -r requirements.txt
```

3. **Download NLTK data**
```python
python -c "import nltk; nltk.download('punkt'); nltk.download('wordnet')"
```

4. **Run the chatbot**

**Terminal version:**
```bash
python chatbot.py
```

**Web version:**
```bash
python app.py
```
Then open http://localhost:5000 in your browser.

## 📁 Project Structure

```
01-simple-ai-chatbot/
├── chatbot.py          # Main chatbot logic
├── app.py              # Flask web application
├── intents.json        # Training data (intents & responses)
├── requirements.txt    # Python dependencies
├── templates/
│   └── index.html      # Web interface
└── README.md           # This file
```

## 🧠 How It Works

1. **Training Phase:**
   - Load intents from `intents.json`
   - Preprocess text (tokenize + lemmatize)
   - Convert text to numerical features using TF-IDF
   - Train Naive Bayes classifier

2. **Prediction Phase:**
   - Take user input
   - Preprocess and vectorize
   - Predict intent using trained model
   - Return random response from matched intent

## 🎯 Customization

To add new intents, edit `intents.json`:

```json
{
  "tag": "new_intent",
  "patterns": ["pattern1", "pattern2"],
  "responses": ["response1", "response2"]
}
```

## 🤝 Contributing

Contributions are welcome! Feel free to open issues or pull requests.

## 📝 License

This project is open source and available under the [MIT License](LICENSE).

## 👨‍💻 Author

- GitHub: [@yourusername](https://github.com/yourusername)

---

Made with ❤️ using Python & Machine Learning
