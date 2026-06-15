from flask import Flask, render_template, request, jsonify, send_file
from face_detection import FaceDetector
import cv2
import numpy as np
import base64
import io
from PIL import Image
import os

app = Flask(__name__)

detector = FaceDetector()

@app.route('/')
def home():
    return render_template('index.html')

@app.route('/detect', methods=['POST'])
def detect():
    if 'image' not in request.files:
        return jsonify({'error': 'No image uploaded'}), 400
    
    file = request.files['image']
    if file.filename == '':
        return jsonify({'error': 'No image selected'}), 400
    
    try:
        file_bytes = np.frombuffer(file.read(), np.uint8)
        image = cv2.imdecode(file_bytes, cv2.IMREAD_COLOR)
        
        if image is None:
            return jsonify({'error': 'Invalid image format'}), 400
        
        result_image, faces = detector.detect_faces_realtime(image)
        
        _, buffer = cv2.imencode('.jpg', result_image)
        img_base64 = base64.b64encode(buffer).decode('utf-8')
        
        return jsonify({
            'success': True,
            'faces': len(faces),
            'details': faces,
            'image': f"data:image/jpeg;base64,{img_base64}"
        })
    
    except Exception as e:
        return jsonify({'error': str(e)}), 500

@app.route('/detect webcam', methods=['POST'])
def detect_webcam():
    try:
        data = request.get_json()
        image_data = data.get('image', '')
        
        if ',' in image_data:
            image_data = image_data.split(',')[1]
        
        image_bytes = base64.b64decode(image_data)
        nparr = np.frombuffer(image_bytes, np.uint8)
        image = cv2.imdecode(nparr, cv2.IMREAD_COLOR)
        
        if image is None:
            return jsonify({'error': 'Invalid image data'}), 400
        
        result_image, faces = detector.detect_faces_realtime(image)
        
        _, buffer = cv2.imencode('.jpg', result_image)
        img_base64 = base64.b64encode(buffer).decode('utf-8')
        
        return jsonify({
            'success': True,
            'faces': len(faces),
            'details': faces,
            'image': f"data:image/jpeg;base64,{img_base64}"
        })
    
    except Exception as e:
        return jsonify({'error': str(e)}), 500

if __name__ == '__main__':
    app.run(debug=True, port=5002)
