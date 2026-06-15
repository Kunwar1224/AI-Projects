# 📧 Spam Email Classifier

An AI-powered spam email classifier that uses Machine Learning to detect spam messages. Built with Python, scikit-learn, and Flask.

## 📸 Features

- Real-time spam detection
- Beautiful web interface
- High accuracy classification
- Confidence score display
- Example messages for testing

## 🚀 How It Works

1. **Preprocessing**: Clean and normalize text
2. **Feature Extraction**: Convert text to numbers using TF-IDF
3. **Classification**: Use Naive Bayes algorithm to predict spam/ham
4. **Output**: Show prediction with confidence score

## 🛠️ Installation

### Prerequisites
- Python 3.8 or higher
- pip

### Steps

1. **Clone the repository**
```bash
git clone https://github.com/yourusername/AI-Projects.git
cd AI-Projects/02-spam-email-classifier
```

2. **Install dependencies**
```bash
pip install -r requirements.txt
```

3. **Run the classifier**

**Terminal version:**
```bash
python spam_classifier.py
```

**Web version:**
```bash
python app.py
```
Then open http://localhost:5001 in your browser.

## 📁 Project Structure

```
02-spam-email-classifier/
├── spam_classifier.py    # Main classifier logic
├── app.py                # Flask web application
├── spam_dataset.csv      # Training data
├── requirements.txt      # Python dependencies
├── templates/
│   └── index.html        # Web interface
└── README.md             # This file
```

## 🧠 How It Works

### 1. Text Preprocessing
```
"Congratulations! You won $1000000" 
    ↓ lowercase
"congratulations! you won $1000000"
    ↓ remove special characters
"congratulations you won"
    ↓ remove stopwords
"congratulations won"
```

### 2. TF-IDF Vectorization
Converts text to numerical features based on word importance.

### 3. Naive Bayes Classification
Probabilistic classifier that works well with text data.

## 🎯 Usage Examples

### Spam Messages:
- "Congratulations! You won a lottery!"
- "URGENT: Send your password now!"
- "Free entry to win a car!"

### Ham (Not Spam) Messages:
- "Hey, are we still meeting tomorrow?"
- "Can you pick up groceries?"
- "Meeting rescheduled to 3 PM."

## 📊 Model Performance

- **Accuracy**: ~95% on test data
- **Precision**: High for both spam and ham
- **Recall**: Good detection rate

## 🔧 Customization

To add more training data, edit `spam_dataset.csv`:
```csv
message,label
"Your message here",spam
"Another message",ham
```

## 🤝 Contributing

Contributions are welcome! Feel free to open issues or pull requests.

## 📝 License

This project is open source and available under the [MIT License](LICENSE).

---

Made with ❤️ using Python & Machine Learning
