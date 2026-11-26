import cv2
import numpy as np

class FaceDetector:
    def __init__(self):
        # Initialize face detection
        self.face_cascade = cv2.CascadeClassifier(
            cv2.data.haarcascades + 'haarcascade_frontalface_default.xml'
        )
        
        # Try to load more accurate face detector
        try:
            self.face_detector_dnn = cv2.FaceDetectorYN.create(
                "face_detection_yunet_2023mar.onnx", "", (320, 320)
            )
            self.use_dnn = True
        except:
            self.use_dnn = False
            print("DNN face detector not available, using Haar cascade")
    
    def detect_face_landmarks(self, frame):
        """Detect face and approximate landmarks"""
        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        
        if self.use_dnn:
            # Use DNN detector if available
            faces = self.face_detector_dnn.detect(gray)
            if faces[1] is not None:
                return True, faces[1][0]  # Return first face
        else:
            # Use Haar cascade as fallback
            faces = self.face_cascade.detectMultiScale(gray, 1.1, 4, minSize=(100, 100))
            if len(faces) > 0:
                # Convert Haar output to similar format
                x, y, w, h = faces[0]
                landmarks = [x, y, w, h]
                return True, landmarks
        
        return False, None
    
    def get_face_bounding_box(self, landmarks):
        """Extract bounding box from landmarks"""
        if len(landmarks) >= 4:
            return int(landmarks[0]), int(landmarks[1]), int(landmarks[2]), int(landmarks[3])
        return 0, 0, 0, 0
    
    def extract_forehead_roi(self, frame, landmarks):
        """Extract forehead region (better for rPPG)"""
        x, y, w, h = self.get_face_bounding_box(landmarks)
        
        # Define forehead region (upper part of face)
        forehead_height = int(h * 0.25)  # Top 25% of face
        forehead_width = int(w * 0.6)    # 60% width centered
        forehead_x = x + int(w * 0.2)    # 20% from left
        forehead_y = y + int(h * 0.05)   # 5% from top
        
        # Ensure coordinates are within frame bounds
        forehead_x = max(0, forehead_x)
        forehead_y = max(0, forehead_y)
        forehead_width = min(forehead_width, frame.shape[1] - forehead_x)
        forehead_height = min(forehead_height, frame.shape[0] - forehead_y)
        
        if forehead_width > 0 and forehead_height > 0:
            roi = frame[forehead_y:forehead_y+forehead_height, 
                       forehead_x:forehead_x+forehead_width]
            return roi
        
        return None
    
    def get_forehead_coords(self, landmarks):
        """Get forehead coordinates for visualization"""
        x, y, w, h = self.get_face_bounding_box(landmarks)
        
        forehead_height = int(h * 0.25)
        forehead_width = int(w * 0.6)
        forehead_x = x + int(w * 0.2)
        forehead_y = y + int(h * 0.05)
        
        return (forehead_x, forehead_y, forehead_x + forehead_width, forehead_y + forehead_height)