# 🔍 Face Detection with OpenCV

A real-time face detection system using OpenCV's Haar Cascade Classifiers. Detect faces in images and webcam streams with high accuracy.

## 📸 Features

- Real-time face detection
- Image upload detection
- Webcam integration
- Eye detection within faces
- Beautiful web interface
- Download detected images

## 🚀 How It Works

1. **Haar Cascade Classifier**: Pre-trained XML model for face detection
2. **Grayscale Conversion**: Convert image to grayscale for faster processing
3. **Feature Detection**: Detect facial features using cascade classifier
4. **Drawing Results**: Draw rectangles around detected faces

## 🛠️ Installation

### Prerequisites
- Python 3.8 or higher
- pip
- Webcam (for webcam feature)

### Steps

1. **Clone the repository**
```bash
git clone https://github.com/yourusername/AI-Projects.git
cd AI-Projects/03-face-detection-opencv
```

2. **Install dependencies**
```bash
pip install -r requirements.txt
```

3. **Run the detector**

**Terminal version:**
```bash
python face_detection.py
```

**Web version:**
```bash
python app.py
```
Then open http://localhost:5002 in your browser.

## 📁 Project Structure

```
03-face-detection-opencv/
├── face_detection.py    # Main detection logic
├── app.py               # Flask web application
├── requirements.txt     # Python dependencies
├── templates/
│   └── index.html       # Web interface
└── README.md            # This file
```

## 🧠 How It Works

### Haar Cascade Classifier

The face detection uses a pre-trained Haar Cascade classifier:

```python
face_cascade = cv2.CascadeClassifier('haarcascade_frontalface_default.xml')
```

### Detection Process

1. **Load Image**
```python
image = cv2.imread('photo.jpg')
```

2. **Convert to Grayscale**
```python
gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
```

3. **Detect Faces**
```python
faces = face_cascade.detectMultiScale(
    gray,
    scaleFactor=1.1,      # Image scaling factor
    minNeighbors=5,        # Min neighbors to confirm face
    minSize=(30, 30)       # Minimum face size
)
```

4. **Draw Rectangles**
```python
for (x, y, w, h) in faces:
    cv2.rectangle(image, (x, y), (x+w, y+h), (0, 255, 0), 2)
```

### Parameters Explained

| Parameter | Description |
|-----------|-------------|
| `scaleFactor` | How much the image size is reduced at each image scale |
| `minNeighbors` | How many neighbors each candidate rectangle should have |
| `minSize` | A possible face is rejected if smaller than this |

## 🎯 Usage Examples

### Image Detection
```python
from face_detection import FaceDetector

detector = FaceDetector()
output_path, faces = detector.detect_from_image('photo.jpg')
print(f"Found {len(faces)} faces!")
```

### Webcam Detection
```python
detector = FaceDetector()
detector.detect_from_webcam()
```

### Real-time Detection
```python
detector = FaceDetector()
result_image, faces = detector.detect_faces_realtime(image)
```

## 📊 Detection Accuracy

- **Frontal faces**: High accuracy (95%+)
- **Side faces**: Medium accuracy
- **Partial faces**: Lower accuracy
- **Multiple faces**: Supported

## 🔧 Customization

### Adjust Detection Sensitivity

```python
faces = face_cascade.detectMultiScale(
    gray,
    scaleFactor=1.05,      # Lower = more sensitive
    minNeighbors=3,        # Lower = more detections
    minSize=(20, 20)       # Smaller minimum size
)
```

### Add Face Blurring

```python
for (x, y, w, h) in faces:
    face_roi = image[y:y+h, x:x+w]
    blurred = cv2.GaussianBlur(face_roi, (99, 99), 30)
    image[y:y+h, x:x+w] = blurred
```

## 🤝 Contributing

Contributions are welcome! Feel free to open issues or pull requests.

## 📝 License

This project is open source and available under the [MIT License](LICENSE).

---

Made with ❤️ using Python & OpenCV
