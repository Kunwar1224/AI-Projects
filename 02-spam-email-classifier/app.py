from flask import Flask, render_template, request, jsonify
from spam_classifier import train_or_load

app = Flask(__name__)

classifier = train_or_load()

@app.route('/')
def home():
    return render_template('index.html')

@app.route('/classify', methods=['POST'])
def classify():
    data = request.get_json()
    message = data.get('message', '')
    
    if not message:
        return jsonify({'error': 'Message khaali hai!'})
    
    result = classifier.predict(message)
    return jsonify(result)

if __name__ == '__main__':
    app.run(debug=True, port=5001)
