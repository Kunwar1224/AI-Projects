import cv2
import os
import urllib.request
import numpy as np
from datetime import datetime

class FaceDetector:
    def __init__(self):
        self.face_cascade = None
        self.eye_cascade = None
        self.load_cascades()
    
    def load_cascades(self):
        face_cascade_path = cv2.data.haarcascades + 'haarcascade_frontalface_default.xml'
        eye_cascade_path = cv2.data.haarcascades + 'haarcascade_eye.xml'
        
        if not os.path.exists(face_cascade_path):
            self.download_cascade(face_cascade_path)
        
        self.face_cascade = cv2.CascadeClassifier(face_cascade_path)
        self.eye_cascade = cv2.CascadeClassifier(eye_cascade_path)
        
        if self.face_cascade.empty():
            raise Exception("Failed to load face cascade classifier")
        
        print("Cascades loaded successfully!")
    
    def download_cascade(self, path):
        url = "https://raw.githubusercontent.com/opencv/opencv/master/data/haarcascades/haarcascade_frontalface_default.xml"
        print("Downloading cascade file...")
        urllib.request.urlretrieve(url, path)
        print("Download complete!")
    
    def detect_faces(self, image, draw=True):
        gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
        
        faces = self.face_cascade.detectMultiScale(
            gray,
            scaleFactor=1.1,
            minNeighbors=5,
            minSize=(30, 30)
        )
        
        results = []
        
        for (x, y, w, h) in faces:
            face_info = {
                'x': int(x),
                'y': int(y),
                'width': int(w),
                'height': int(h),
                'area': int(w * h)
            }
            results.append(face_info)
            
            if draw:
                cv2.rectangle(image, (x, y), (x+w, y+h), (0, 255, 0), 2)
                
                roi_gray = gray[y:y+h, x:x+w]
                roi_color = image[y:y+h, x:x+w]
                
                eyes = self.eye_cascade.detectMultiScale(roi_gray)
                for (ex, ey, ew, eh) in eyes:
                    cv2.rectangle(roi_color, (ex, ey), (ex+ew, ey+eh), (255, 0, 0), 2)
        
        return image, results
    
    def detect_from_image(self, image_path, output_path=None):
        if not os.path.exists(image_path):
            raise FileNotFoundError(f"Image not found: {image_path}")
        
        image = cv2.imread(image_path)
        if image is None:
            raise Exception(f"Failed to read image: {image_path}")
        
        result_image, faces = self.detect_faces(image)
        
        if output_path is None:
            timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
            output_path = f"detected_{timestamp}.jpg"
        
        cv2.imwrite(output_path, result_image)
        
        print(f"\nDetection Results:")
        print(f"  Faces found: {len(faces)}")
        for i, face in enumerate(faces):
            print(f"  Face {i+1}: Position({face['x']}, {face['y']}), Size({face['width']}x{face['height']})")
        print(f"  Output saved: {output_path}")
        
        return output_path, faces
    
    def detect_from_webcam(self, save_frames=True):
        cap = cv2.VideoCapture(0)
        
        if not cap.isOpened():
            raise Exception("Cannot open webcam")
        
        print("\nWebcam Detection Started!")
        print("Press 'q' to quit")
        print("Press 's' to save current frame")
        
        frame_count = 0
        
        while True:
            ret, frame = cap.read()
            if not ret:
                break
            
            result_frame, faces = self.detect_faces(frame)
            
            cv2.putText(result_frame, f"Faces: {len(faces)}", (10, 30),
                       cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 255, 0), 2)
            
            cv2.imshow('Face Detection - Press q to quit', result_frame)
            
            key = cv2.waitKey(1) & 0xFF
            if key == ord('q'):
                break
            elif key == ord('s') and save_frames:
                frame_count += 1
                filename = f"webcam_frame_{frame_count}.jpg"
                cv2.imwrite(filename, result_frame)
                print(f"Saved: {filename}")
        
        cap.release()
        cv2.destroyAllWindows()
        print(f"\nDetection ended. {frame_count} frames saved.")
    
    def detect_faces_realtime(self, image):
        result_image, faces = self.detect_faces(image)
        return result_image, faces

def main():
    detector = FaceDetector()
    
    print("\n" + "="*50)
    print("FACE DETECTION WITH OPENCV")
    print("="*50)
    print("1. Detect from image")
    print("2. Detect from webcam")
    print("="*50)
    
    choice = input("\nSelect option (1 or 2): ").strip()
    
    if choice == '1':
        image_path = input("Enter image path: ").strip()
        if not image_path:
            image_path = "test.jpg"
        
        try:
            output_path, faces = detector.detect_from_image(image_path)
            print(f"\nSuccess! {len(faces)} face(s) detected.")
        except Exception as e:
            print(f"Error: {e}")
    
    elif choice == '2':
        try:
            detector.detect_from_webcam()
        except Exception as e:
            print(f"Error: {e}")
    
    else:
        print("Invalid option!")

if __name__ == "__main__":
    main()
