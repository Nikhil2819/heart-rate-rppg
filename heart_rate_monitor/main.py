import cv2
import numpy as np
import time
import matplotlib.pyplot as plt
from heart_rate_calculator import HeartRateCalculator
from utils.face_detector import FaceDetector

class RealTimeHeartRateMonitor:
    def __init__(self):
        self.face_detector = FaceDetector()
        self.hr_calculator = HeartRateCalculator()
        self.buffer_size = 150  # 5 seconds at 30 fps (reduced for faster processing)
        self.signal_buffer = []
        self.heart_rates = []
        self.last_hr_update = 0
        self.current_hr = 0
        self.fig = None
        self.ax = None
        
    def start_monitoring(self):
        """Start real-time heart rate monitoring using matplotlib"""
        cap = cv2.VideoCapture(0)  # Use default camera
        
        if not cap.isOpened():
            print("Error: Could not open camera")
            return
        
        print("Starting real-time heart rate monitoring...")
        print("Instructions:")
        print("- Ensure good lighting")
        print("- Keep face centered and still")
        print("- Close the plot window to quit")
        
        # Setup matplotlib for real-time display
        plt.ion()  # Turn on interactive mode
        self.fig, self.ax = plt.subplots(figsize=(10, 6))
        self.fig.canvas.manager.set_window_title('Real-Time Heart Rate Monitor')
        
        frame_count = 0
        start_time = time.time()
        
        try:
            while plt.fignum_exists(self.fig.number):  # Check if window is still open
                ret, frame = cap.read()
                if not ret:
                    print("Error: Failed to capture frame")
                    break
                
                frame_count += 1
                
                # Process frame
                processed_frame, hr_available = self.process_frame(frame, frame_count)
                
                # Calculate FPS
                elapsed_time = time.time() - start_time
                fps = frame_count / elapsed_time if elapsed_time > 0 else 0
                
                # Convert BGR to RGB for matplotlib
                rgb_frame = cv2.cvtColor(processed_frame, cv2.COLOR_BGR2RGB)
                
                # Update display
                self.ax.clear()
                self.ax.imshow(rgb_frame)
                self.ax.set_title(f'Real-Time Heart Rate Monitor | FPS: {fps:.1f}')
                self.ax.axis('off')
                
                # Add status text
                status = "Calculating..." if not hr_available else f"HR: {self.current_hr:.1f} BPM"
                status_color = "red" if not hr_available else "green"
                self.ax.text(0.02, 0.98, status, transform=self.ax.transAxes, 
                           fontsize=12, color=status_color, weight='bold',
                           verticalalignment='top', bbox=dict(boxstyle='round', facecolor='white', alpha=0.8))
                
                # Add instructions
                self.ax.text(0.02, 0.02, "Close window to exit", transform=self.ax.transAxes,
                           fontsize=10, color='blue', verticalalignment='bottom',
                           bbox=dict(boxstyle='round', facecolor='white', alpha=0.8))
                
                plt.pause(0.001)  # Small pause to update display
                
                # Check for window close event
                if not plt.fignum_exists(self.fig.number):
                    break
                    
        except KeyboardInterrupt:
            print("\nMonitoring stopped by user")
        finally:
            cap.release()
            plt.ioff()
            plt.close()
            
            # Print final results
            if self.heart_rates:
                print(f"\nFinal Heart Rate Analysis:")
                print(f"Average HR: {np.mean(self.heart_rates):.1f} BPM")
                print(f"HR Range: {np.min(self.heart_rates):.1f} - {np.max(self.heart_rates):.1f} BPM")
    
    def process_frame(self, frame, frame_count):
        """Process each frame for heart rate calculation"""
        # Detect face and landmarks
        face_detected, landmarks = self.face_detector.detect_face_landmarks(frame)
        
        if face_detected and landmarks is not None:
            # Draw face bounding box
            x, y, w, h = self.face_detector.get_face_bounding_box(landmarks)
            cv2.rectangle(frame, (x, y), (x + w, y + h), (0, 255, 0), 2)
            
            # Extract ROI (forehead region - better for rPPG)
            roi = self.face_detector.extract_forehead_roi(frame, landmarks)
            
            if roi is not None and roi.size > 0:
                # Extract PPG signal from ROI
                signal_value = self.hr_calculator.extract_ppg_signal(roi)
                self.signal_buffer.append(signal_value)
                
                # Keep buffer at fixed size
                if len(self.signal_buffer) > self.buffer_size:
                    self.signal_buffer.pop(0)
                
                # Calculate heart rate when we have enough data
                if len(self.signal_buffer) == self.buffer_size:
                    hr = self.hr_calculator.calculate_heart_rate(self.signal_buffer)
                    
                    if hr is not None and 40 <= hr <= 180:  # Valid HR range
                        self.heart_rates.append(hr)
                        
                        # Update current HR with moving average (last 5 values)
                        if len(self.heart_rates) >= 5:
                            self.current_hr = np.mean(self.heart_rates[-5:])
                        else:
                            self.current_hr = np.mean(self.heart_rates)
                        
                        self.last_hr_update = frame_count
                
                # Display heart rate if we have a recent calculation
                if (frame_count - self.last_hr_update) < 90:  # Show for 3 seconds
                    # Draw ROI on frame for visualization
                    roi_coords = self.face_detector.get_forehead_coords(landmarks)
                    cv2.rectangle(frame, 
                                (roi_coords[0], roi_coords[1]), 
                                (roi_coords[2], roi_coords[3]), 
                                (255, 0, 0), 2)
                    
                    # Add heart rate text to frame
                    hr_color = (0, 255, 0)  # Green for normal range
                    if self.current_hr > 100:
                        hr_color = (0, 255, 255)  # Yellow for elevated
                    elif self.current_hr < 60:
                        hr_color = (255, 255, 0)  # Blue for low
                    
                    cv2.putText(frame, f'HR: {self.current_hr:.1f} BPM', 
                               (x, y - 10), cv2.FONT_HERSHEY_SIMPLEX, 
                               0.7, hr_color, 2)
                    
                    return frame, True
        
        # If no face detected or insufficient data
        cv2.putText(frame, "Face not detected or insufficient data", 
                   (50, 50), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 0, 255), 2)
        return frame, False

def main():
    monitor = RealTimeHeartRateMonitor()
    monitor.start_monitoring()

if __name__ == "__main__":
    main()