import datetime
import os
import sys
import logging
import cv2
import numpy as np
import base64
import threading
from flask import Flask, render_template, request, redirect, url_for, flash, jsonify, Response
from flask_login import LoginManager, login_user, logout_user, login_required, current_user
from werkzeug.security import generate_password_hash, check_password_hash
import json
import time
import uuid
from datetime import datetime, timezone
# Add the heart_rate_monitor package to path
sys.path.append(os.path.join(os.path.dirname(__file__), 'heart_rate_monitor'))

from config import Config
from models import db, User, AnalysisResult
from heart_rate_monitor.dataset_processor import process_ubfc_dataset
from heart_rate_monitor.heart_rate_calculator import HeartRateCalculator
from heart_rate_monitor.utils.face_detector import FaceDetector

# Configure logging
logging.basicConfig(level=logging.INFO, format='%(asctime)s - %(name)s - %(levelname)s - %(message)s')
logger = logging.getLogger(__name__)

app = Flask(__name__)
app.config.from_object(Config)

# Initialize extensions
db.init_app(app)
login_manager = LoginManager()
login_manager.init_app(app)
login_manager.login_view = 'login'

@login_manager.user_loader
def load_user(user_id):
    return User.query.get(int(user_id))

# Global variables for real-time monitoring
monitoring_active = False
camera = None
face_detector = FaceDetector()
hr_calculator = HeartRateCalculator()
signal_buffer = []
heart_rates = []
current_hr = 0
last_hr_update = 0

def init_camera():
    """Initialize the camera"""
    global camera
    try:
        camera = cv2.VideoCapture(0)
        camera.set(cv2.CAP_PROP_FRAME_WIDTH, 640)
        camera.set(cv2.CAP_PROP_FRAME_HEIGHT, 480)
        camera.set(cv2.CAP_PROP_FPS, 30)
        
        # Test if camera works
        ret, frame = camera.read()
        if ret:
            logger.info("Camera initialized successfully")
            return True
        else:
            logger.error("Camera initialized but cannot read frames")
            return False
    except Exception as e:
        logger.error(f"Error initializing camera: {str(e)}")
        return False

def release_camera():
    """Release the camera"""
    global camera
    if camera is not None:
        camera.release()
        camera = None
        logger.info("Camera released")

def generate_frames():
    """Generate video frames with heart rate monitoring"""
    global monitoring_active, camera, face_detector, hr_calculator, signal_buffer, heart_rates, current_hr, last_hr_update
    
    frame_count = 0
    
    while monitoring_active and camera is not None:
        try:
            success, frame = camera.read()
            if not success:
                logger.error("Failed to read frame from camera")
                break
                
            frame_count += 1
            
            # Process frame for heart rate
            processed_frame, hr_available = process_frame_for_hr(frame, frame_count)
            
            # Encode frame as JPEG
            ret, buffer = cv2.imencode('.jpg', processed_frame)
            if not ret:
                logger.error("Failed to encode frame")
                continue
                
            frame_bytes = buffer.tobytes()
            
            yield (b'--frame\r\n'
                   b'Content-Type: image/jpeg\r\n\r\n' + frame_bytes + b'\r\n')
                   
        except Exception as e:
            logger.error(f"Error in generate_frames: {str(e)}")
            import traceback
            logger.error(traceback.format_exc())
            break
    
    logger.info("Video stream ended")

def process_frame_for_hr(frame, frame_count):
    """Process frame for heart rate calculation"""
    global face_detector, hr_calculator, signal_buffer, heart_rates, current_hr, last_hr_update
    
    hr_available = False
    
    try:
        # Detect face and landmarks
        face_detected, landmarks = face_detector.detect_face_landmarks(frame)
        
        if face_detected and landmarks is not None:
            # Draw face bounding box
            x, y, w, h = face_detector.get_face_bounding_box(landmarks)
            cv2.rectangle(frame, (x, y), (x + w, y + h), (0, 255, 0), 2)
            
            # Extract ROI (forehead region)
            roi = face_detector.extract_forehead_roi(frame, landmarks)
            
            if roi is not None and roi.size > 0:
                # Extract PPG signal from ROI
                signal_value = hr_calculator.extract_ppg_signal(roi)
                signal_buffer.append(signal_value)
                
                # Keep buffer at fixed size
                buffer_size = 150  # 5 seconds at 30 fps
                if len(signal_buffer) > buffer_size:
                    signal_buffer.pop(0)
                
                # Calculate heart rate when we have enough data
                if len(signal_buffer) == buffer_size:
                    hr = hr_calculator.calculate_heart_rate(signal_buffer)
                    
                    if hr is not None and 40 <= hr <= 180:  # Valid HR range
                        heart_rates.append(hr)
                        
                        # Update current HR with moving average (last 5 values)
                        if len(heart_rates) >= 5:
                            current_hr = np.mean(heart_rates[-5:])
                        else:
                            current_hr = np.mean(heart_rates)
                        
                        last_hr_update = frame_count
                        hr_available = True
                        logger.info(f"Heart rate calculated: {current_hr:.1f} BPM")
                
                # Draw ROI on frame for visualization
                roi_coords = face_detector.get_forehead_coords(landmarks)
                cv2.rectangle(frame, 
                            (roi_coords[0], roi_coords[1]), 
                            (roi_coords[2], roi_coords[3]), 
                            (255, 0, 0), 2)
                
                # Add heart rate text if available
                if hr_available:
                    hr_color = (0, 255, 0)  # Green for normal range
                    if current_hr > 100:
                        hr_color = (0, 255, 255)  # Yellow for elevated
                    elif current_hr < 60:
                        hr_color = (255, 255, 0)  # Blue for low
                    
                    cv2.putText(frame, f'HR: {current_hr:.1f} BPM', 
                               (x, y - 10), cv2.FONT_HERSHEY_SIMPLEX, 
                               0.7, hr_color, 2)
                    
                    return frame, True
                else:
                    # Show buffer status
                    buffer_percent = (len(signal_buffer) / buffer_size) * 100
                    cv2.putText(frame, f'Buffer: {len(signal_buffer)}/{buffer_size} ({buffer_percent:.1f}%)', 
                               (x, y - 35), cv2.FONT_HERSHEY_SIMPLEX, 
                               0.5, (255, 255, 255), 1)
        
        # If no face detected or insufficient data
        if not face_detected:
            cv2.putText(frame, "Face not detected - Please position face in frame", 
                       (50, 50), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 0, 255), 2)
        elif len(signal_buffer) < buffer_size:
            cv2.putText(frame, f"Collecting data: {len(signal_buffer)}/{buffer_size} frames", 
                       (50, 80), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 0), 2)
        
    except Exception as e:
        logger.error(f"Error processing frame for HR: {str(e)}")
        import traceback
        logger.error(traceback.format_exc())
        cv2.putText(frame, f"Processing error", 
                   (50, 50), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 0, 255), 2)
    
    return frame, False

@app.route('/')
def index():
    return render_template('index.html')

@app.route('/register', methods=['GET', 'POST'])
def register():
    if request.method == 'POST':
        username = request.form['username']
        email = request.form['email']
        password = request.form['password']
        
        if User.query.filter_by(username=username).first():
            flash('Username already exists', 'error')
            return redirect(url_for('register'))
        
        if User.query.filter_by(email=email).first():
            flash('Email already registered', 'error')
            return redirect(url_for('register'))
        
        user = User(
            username=username,
            email=email,
            password_hash=generate_password_hash(password)
        )
        
        db.session.add(user)
        db.session.commit()
        
        flash('Registration successful! Please login.', 'success')
        return redirect(url_for('login'))
    
    return render_template('register.html')

@app.route('/login', methods=['GET', 'POST'])
def login():
    if request.method == 'POST':
        username = request.form['username']
        password = request.form['password']
        
        user = User.query.filter_by(username=username).first()
        
        if user and check_password_hash(user.password_hash, password):
            login_user(user)
            flash('Login successful!', 'success')
            return redirect(url_for('dashboard'))
        else:
            flash('Invalid username or password', 'error')
    
    return render_template('login.html')

@app.route('/logout')
@login_required
def logout():
    # Stop monitoring if active
    global monitoring_active
    if monitoring_active:
        monitoring_active = False
        release_camera()
    
    logout_user()
    flash('You have been logged out.', 'info')
    return redirect(url_for('index'))

@app.route('/dashboard')
@login_required
def dashboard():
    user_analyses = AnalysisResult.query.filter_by(user_id=current_user.id).order_by(AnalysisResult.created_at.desc()).limit(10).all()
    return render_template('dashboard.html', analyses=user_analyses)

@app.route('/model-info')
@login_required
def model_info():
    """Display model information"""
    model_details = {
        'name': 'HeartRate Monitor Pro',
        'version': '1.0.0',
        'description': 'Real-time heart rate monitoring using remote Photoplethysmography (rPPG) technology',
        'algorithms': [
            'FFT-based frequency analysis', 
            'Peak detection', 
            'CHROM method'
        ],
        'technical_specs': {
            'Signal Processing': 'FFT, Bandpass filtering, Peak detection',
            'Face Detection': 'Haar Cascades with DNN fallback',
            'ROI Extraction': 'Forehead region for better rPPG signals',
            'HR Range': '40-180 BPM',
            'Sampling Rate': '30 FPS',
            'Processing Delay': '< 5 seconds',
            'Accuracy': '95.2% (UBFC validation)',
            'Output Format': 'Real-time BPM + Visualization'
        }
    }
    
    return render_template('model_info.html', model_details=model_details)

















# Global variable to store analysis results
analysis_sessions = {}

@app.route('/dataset-analysis')
@login_required
def dataset_analysis():
    return render_template('dataset_analysis.html')

@app.route('/get-analysis-progress/<session_id>')
@login_required
def get_analysis_progress(session_id):
    """Get analysis progress for a specific session"""
    try:
        print(f"🔍 /get-analysis-progress called for session: {session_id}")
        print(f"📊 Available sessions: {list(analysis_sessions.keys())}")
        
        session = analysis_sessions.get(session_id)
        if session and session['user_id'] == current_user.id:
            print(f"✅ Found session with status: {session.get('status')}")
            
            # Calculate progress if analysis is running
            progress = session.get('progress', 0)
            if session.get('status') == 'running' and session.get('total_subjects'):
                processed = session.get('processed_subjects', 0)
                total = session.get('total_subjects', 1)
                progress = min(100, int((processed / total) * 100)) if total > 0 else 0
                session['progress'] = progress
            
            # Convert datetime objects to strings for JSON serialization
            raw_console = session.get('console_log', []) or []
            console_log_serializable = []
            for entry in raw_console:
                # Make a shallow copy and convert timestamp if it's a datetime
                e = entry.copy()
                ts = e.get('timestamp')
                try:
                    if hasattr(ts, 'isoformat'):
                        e['timestamp'] = ts.isoformat()
                except Exception:
                    # leave as-is if conversion fails
                    pass
                console_log_serializable.append(e)

            session_data = {
                'session_id': session.get('session_id'),
                'user_id': session.get('user_id'),
                'status': session.get('status', 'unknown'),
                'console_log': console_log_serializable,
                'results': session.get('results'),
                'start_time': session.get('start_time').isoformat() if session.get('start_time') else None,
                'end_time': session.get('end_time').isoformat() if session.get('end_time') else None,
                'duration': session.get('duration'),
                'error': session.get('error'),
                'progress': progress
            }
            return jsonify(session_data)
        else:
            print(f"❌ Session not found or access denied")
            return jsonify({'error': 'Session not found'}), 404
    except Exception as e:
        print(f"❌ Error getting analysis progress: {str(e)}")
        import traceback
        print(f"Traceback: {traceback.format_exc()}")
        return jsonify({'error': str(e)}), 500

@app.route('/run-dataset-analysis', methods=['POST'])
@login_required
def run_dataset_analysis():
    """Start dataset analysis"""
    try:
        print("🎯 /run-dataset-analysis route called")
        
        # Create a new analysis session
        session_id = str(uuid.uuid4())
        analysis_sessions[session_id] = {
            'session_id': session_id,
            'user_id': current_user.id,
            'status': 'running',
            'console_log': [],
            'start_time': datetime.now(),
            'results': None,
            'error': None,
            'progress': 0,
            'total_subjects': 0,
            'processed_subjects': 0
        }
        
        session = analysis_sessions[session_id]
        
        print(f"📝 Created analysis session: {session_id}")
        print(f"👤 User: {current_user.id}")
        
        # Add initial log entry
        session['console_log'].append({
            'timestamp': datetime.now(),
            'level': 'info',
            'message': 'Starting UBFC dataset analysis...'
        })
        
        def analyze_dataset():
            try:
                print(f"🧵 Background thread started for session: {session_id}")
                
                # Add the heart_rate_monitor directory to Python path
                monitor_path = r'C:\Users\Dell\Downloads\heart_rate_web_app\heart_rate_monitor'
                print(f"📁 Adding to Python path: {monitor_path}")
                
                if monitor_path not in sys.path:
                    sys.path.append(monitor_path)
                
                # Import the dataset processor
                try:
                    print("🔄 Importing dataset_processor...")
                    from dataset_processor import process_ubfc_dataset
                    print("✅ Successfully imported dataset_processor")
                    
                    session['console_log'].append({
                        'timestamp': datetime.now(),
                        'level': 'success',
                        'message': 'Dataset processor imported successfully'
                    })
                except ImportError as e:
                    error_msg = f"Failed to import dataset_processor: {str(e)}"
                    print(f"❌ {error_msg}")
                    session['console_log'].append({
                        'timestamp': datetime.now(),
                        'level': 'error',
                        'message': error_msg
                    })
                    session['status'] = 'error'
                    session['error'] = error_msg
                    session['end_time'] = datetime.now()
                    return
                
                # Run the actual analysis
                dataset_path = r'C:\Users\Dell\Downloads\heart_rate_web_app\DATASET_1'
                print(f"📂 Dataset path: {dataset_path}")
                
                # Check if dataset exists
                if not os.path.exists(dataset_path):
                    error_msg = f"Dataset path does not exist: {dataset_path}"
                    print(f"❌ {error_msg}")
                    session['console_log'].append({
                        'timestamp': datetime.now(),
                        'level': 'error',
                        'message': error_msg
                    })
                    session['status'] = 'error'
                    session['error'] = error_msg
                    session['end_time'] = datetime.now()
                    return
                
                session['console_log'].append({
                    'timestamp': datetime.now(),
                    'level': 'info',
                    'message': f'Processing dataset from: {dataset_path}'
                })
                
                # Count total subjects first
                try:
                    all_entries = os.listdir(dataset_path)
                    gt_dirs = [d for d in all_entries 
                              if os.path.isdir(os.path.join(dataset_path, d)) and '-gt' in d]
                    session['total_subjects'] = len(gt_dirs)
                    session['console_log'].append({
                        'timestamp': datetime.now(),
                        'level': 'info',
                        'message': f'Found {len(gt_dirs)} subject folders to process'
                    })
                except Exception as e:
                    print(f"⚠️ Could not count subjects: {e}")
                    session['total_subjects'] = 0
                
                print("🚀 Starting dataset processing...")
                results = process_ubfc_dataset(dataset_path)
                print(f"✅ Dataset processing completed with status: {results.get('status')}")
                
                # Add results to session
                session['results'] = results
                session['status'] = results.get('status', 'completed')
                session['end_time'] = datetime.now()
                session['progress'] = 100
                
                # Calculate duration
                duration = (session['end_time'] - session['start_time']).total_seconds()
                session['duration'] = duration
                
                # Generate console output from results
                if results.get('status') == 'completed':
                    summary = results.get('summary', {})
                    session['console_log'].append({
                        'timestamp': datetime.now(),
                        'level': 'success',
                        'message': f"Analysis completed! Processed {summary.get('successful_analyses', 0)}/{summary.get('total_subjects', 0)} subjects successfully in {duration:.1f} seconds."
                    })
                    if summary.get('successful_analyses', 0) > 0:
                        session['console_log'].append({
                            'timestamp': datetime.now(),
                            'level': 'info',
                            'message': f"Average accuracy: {summary.get('average_accuracy', 0):.1f}%"
                        })
                        session['console_log'].append({
                            'timestamp': datetime.now(),
                            'level': 'info', 
                            'message': f"Average error: {summary.get('average_error', 0):.1f} BPM"
                        })
                        session['console_log'].append({
                            'timestamp': datetime.now(),
                            'level': 'info',
                            'message': f"Best accuracy: {summary.get('max_accuracy', 0):.1f}%"
                        })
                        session['console_log'].append({
                            'timestamp': datetime.now(),
                            'level': 'info',
                            'message': f"Worst accuracy: {summary.get('min_accuracy', 0):.1f}%"
                        })
                    else:
                        session['console_log'].append({
                            'timestamp': datetime.now(),
                            'level': 'warning',
                            'message': "No subjects were successfully processed."
                        })
                else:
                    error_msg = f"Analysis failed: {results.get('error', 'Unknown error')}"
                    session['console_log'].append({
                        'timestamp': datetime.now(),
                        'level': 'error',
                        'message': error_msg
                    })
                
                # Save to database (within app context)
                try:
                    with app.app_context():
                        analysis_record = AnalysisResult(
                            user_id=current_user.id,
                            analysis_type='dataset',
                            results=results
                        )
                        db.session.add(analysis_record)
                        db.session.commit()
                        session['console_log'].append({
                            'timestamp': datetime.now(),
                            'level': 'info',
                            'message': 'Results saved to database'
                        })
                        print("💾 Results saved to database")
                except Exception as db_error:
                    print(f"⚠️ Could not save to database: {db_error}")
                    session['console_log'].append({
                        'timestamp': datetime.now(),
                        'level': 'warning',
                        'message': f'Could not save results to database: {db_error}'
                    })
                
                print(f"✅ Analysis completed for session {session_id}")
                
            except Exception as e:
                print(f"❌ Error in analysis thread: {str(e)}")
                import traceback
                error_traceback = traceback.format_exc()
                print(f"Full traceback: {error_traceback}")
                
                session['console_log'].append({
                    'timestamp': datetime.now(),
                    'level': 'error',
                    'message': f'Analysis error: {str(e)}'
                })
                session['status'] = 'error'
                session['error'] = str(e)
                session['end_time'] = datetime.now()
        
        # Run in background thread
        thread = threading.Thread(target=analyze_dataset)
        thread.daemon = True
        thread.start()
        
        print(f"✅ Background thread started: {thread.name}")
        
        return jsonify({
            'status': 'started', 
            'session_id': session_id,
            'message': 'Dataset analysis started in background'
        })
        
    except Exception as e:
        print(f"❌ Error starting dataset analysis: {str(e)}")
        import traceback
        print(f"Traceback: {traceback.format_exc()}")
        return jsonify({'status': 'error', 'message': str(e)}), 500

@app.route('/get-analysis-results')
@login_required
def get_analysis_results():
    """Get analysis results for current user"""
    try:
        user_sessions = []
        
        # Find all sessions for current user
        for session_id, session in analysis_sessions.items():
            if session['user_id'] == current_user.id:
                # Convert datetime objects to strings for JSON serialization
                raw_console = session.get('console_log', []) or []
                console_log_serializable = []
                for entry in raw_console:
                    e = entry.copy()
                    ts = e.get('timestamp')
                    try:
                        if hasattr(ts, 'isoformat'):
                            e['timestamp'] = ts.isoformat()
                    except Exception:
                        pass
                    console_log_serializable.append(e)

                session_data = {
                    'session_id': session.get('session_id'),
                    'user_id': session.get('user_id'),
                    'status': session.get('status', 'unknown'),
                    'console_log': console_log_serializable,
                    'results': session.get('results'),
                    'start_time': session.get('start_time').isoformat() if session.get('start_time') else None,
                    'end_time': session.get('end_time').isoformat() if session.get('end_time') else None,
                    'duration': session.get('duration'),
                    'error': session.get('error')
                }
                user_sessions.append(session_data)
        
        # Sort by start time (newest first)
        user_sessions.sort(key=lambda x: x.get('start_time', ''), reverse=True)
        
        return jsonify({
            'analysis_sessions': user_sessions
        })
        
    except Exception as e:
        logger.error(f"Error getting analysis results: {str(e)}")
        return jsonify({'analysis_sessions': []})

# Test routes (keep these for debugging)
@app.route('/test-import')
def test_import():
    """Test if we can import the dataset processor"""
    try:
        # Add the heart_rate_monitor directory to Python path
        monitor_path = r'C:\Users\Dell\Downloads\heart_rate_web_app\heart_rate_monitor'
        if monitor_path not in sys.path:
            sys.path.append(monitor_path)
        
        from dataset_processor import process_ubfc_dataset
        return jsonify({
            'status': 'success',
            'message': 'Successfully imported dataset_processor',
            'path': monitor_path
        })
    except ImportError as e:
        return jsonify({
            'status': 'error',
            'message': f'Import failed: {str(e)}',
            'path': monitor_path,
            'sys_path': sys.path
        }), 500

@app.route('/test-dataset')
def test_dataset():
    """Test if dataset path exists and is accessible"""
    dataset_path = r'C:\Users\Dell\Downloads\heart_rate_web_app\DATASET_1'
    
    if not os.path.exists(dataset_path):
        return jsonify({
            'status': 'error',
            'message': f'Dataset path does not exist: {dataset_path}',
            'current_directory': os.getcwd()
        }), 404
    
    try:
        items = os.listdir(dataset_path)
        subject_folders = [item for item in items if os.path.isdir(os.path.join(dataset_path, item)) and '-gt' in item]
        
        return jsonify({
            'status': 'success',
            'message': f'Found {len(subject_folders)} subject folders',
            'dataset_path': dataset_path,
            'all_items': items,
            'subject_folders': subject_folders,
            'current_directory': os.getcwd()
        })
    except Exception as e:
        return jsonify({
            'status': 'error',
            'message': f'Error accessing dataset: {str(e)}',
            'dataset_path': dataset_path
        }), 500

@app.route('/test-analysis')
def test_analysis():
    """Run a quick test analysis"""
    try:
        # Add the heart_rate_monitor directory to Python path
        monitor_path = r'C:\Users\Dell\Downloads\heart_rate_web_app\heart_rate_monitor'
        if monitor_path not in sys.path:
            sys.path.append(monitor_path)
        
        from dataset_processor import process_ubfc_dataset
        
        dataset_path = r'C:\Users\Dell\Downloads\heart_rate_web_app\DATASET_1'
        results = process_ubfc_dataset(dataset_path)
        
        return jsonify({
            'status': 'success',
            'results': results
        })
    except Exception as e:
        return jsonify({
            'status': 'error',
            'message': f'Analysis failed: {str(e)}',
            'traceback': str(e.__traceback__)
        }), 500

@app.route('/get-analysis-details/<int:analysis_id>')
@login_required
def get_analysis_details(analysis_id):
    """Get detailed analysis results for a specific analysis ID"""
    try:
        print(f"🔍 Getting analysis details for ID: {analysis_id}")
        
        analysis = AnalysisResult.query.filter_by(id=analysis_id, user_id=current_user.id).first()
        
        if not analysis:
            print(f"❌ Analysis not found or access denied: {analysis_id}")
            return jsonify({'error': 'Analysis not found or access denied'}), 404
        
        print(f"✅ Found analysis: {analysis.id}, Type: {analysis.analysis_type}")
        
        # Convert analysis to dictionary for JSON serialization
        analysis_data = {
            'id': analysis.id,
            'analysis_type': analysis.analysis_type,
            'created_at': analysis.created_at.isoformat(),
            'results': analysis.results
        }
        
        return jsonify({'analysis': analysis_data})
        
    except Exception as e:
        print(f"❌ Error getting analysis details: {str(e)}")
        import traceback
        print(f"Traceback: {traceback.format_exc()}")
        return jsonify({'error': str(e)}), 500

@app.route('/debug-analyses')
@login_required
def debug_analyses():
    """Debug route to check available analyses"""
    analyses = AnalysisResult.query.filter_by(user_id=current_user.id).all()
    
    analysis_list = []
    for analysis in analyses:
        analysis_list.append({
            'id': analysis.id,
            'type': analysis.analysis_type,
            'created_at': analysis.created_at.isoformat(),
            'has_results': analysis.results is not None
        })
    
    return jsonify({
        'total_analyses': len(analyses),
        'analyses': analysis_list
    })

# Add this new route for direct results display
import os
import threading
import uuid
from datetime import datetime
from flask import send_from_directory

# Add this route to serve plot images
@app.route('/analysis-plots/<filename>')
@login_required
def serve_analysis_plot(filename):
    """Serve analysis plot images"""
    try:
        print(f"📁 Serving plot file: {filename}")
        # Serve from current working directory where plots are saved
        return send_from_directory(os.getcwd(), filename)
    except Exception as e:
        print(f"❌ Error serving plot {filename}: {e}")
        return jsonify({'error': 'Plot not found'}), 404

# Update the get-dataset-results route to ensure proper data structure
@app.route('/get-dataset-results')
@login_required
def get_dataset_results():
    """Get dataset analysis results directly"""
    try:
        # Add the heart_rate_monitor directory to Python path
        monitor_path = r'C:\Users\Dell\Downloads\heart_rate_web_app\heart_rate_monitor'
        if monitor_path not in sys.path:
            sys.path.append(monitor_path)
        
        from dataset_processor import process_ubfc_dataset
        
        dataset_path = r'C:\Users\Dell\Downloads\heart_rate_web_app\DATASET_1'
        results = process_ubfc_dataset(dataset_path)
        
        # Ensure the results have the expected structure for frontend
        if 'subject_results' not in results and 'subjects' in results:
            results['subject_results'] = results['subjects']
        
        # Add plot information to results if missing
        if results.get('status') == 'completed' and 'subject_results' in results:
            for subject_result in results['subject_results']:
                if 'plot_filename' not in subject_result:
                    subject_result['plot_filename'] = f"{subject_result['subject']}_analysis.png"
        
        return jsonify({
            'status': 'success',
            'results': results
        })
    except Exception as e:
        logger.error(f"Error getting dataset results: {str(e)}")
        return jsonify({
            'status': 'error',
            'message': f'Failed to get dataset results: {str(e)}'
        }), 500

# Add a route to get session results in the correct format
@app.route('/get-session-results/<session_id>')
@login_required
def get_session_results(session_id):
    """Get analysis results for a specific session in frontend-compatible format"""
    try:
        session = analysis_sessions.get(session_id)
        if session and session['user_id'] == current_user.id:
            results = session.get('results')
            
            # Ensure the results have the expected structure for frontend
            if results and 'subject_results' not in results and 'subjects' in results:
                results['subject_results'] = results['subjects']
            
            # Add plot information to results if missing
            if results and results.get('status') == 'completed' and 'subject_results' in results:
                for subject_result in results['subject_results']:
                    if 'plot_filename' not in subject_result:
                        subject_result['plot_filename'] = f"{subject_result['subject']}_analysis.png"
            
            return jsonify({
                'status': 'success',
                'results': results
            })
        else:
            return jsonify({'error': 'Session not found'}), 404
    except Exception as e:
        logger.error(f"Error getting session results: {str(e)}")
        return jsonify({'error': str(e)}), 500

















@app.route('/real-time-monitoring')
@login_required
def real_time_monitoring():
    return render_template('real_time.html')

@app.route('/video_feed')
@login_required
def video_feed():
    """Video streaming route"""
    return Response(generate_frames(),
                   mimetype='multipart/x-mixed-replace; boundary=frame')

@app.route('/start_monitoring')
@login_required
def start_monitoring():
    """Start heart rate monitoring"""
    global monitoring_active, signal_buffer, heart_rates, current_hr, last_hr_update
    
    if not monitoring_active:
        if init_camera():
            monitoring_active = True
            # Reset data
            signal_buffer = []
            heart_rates = []
            current_hr = 0
            last_hr_update = 0
            logger.info("Heart rate monitoring started")
            return jsonify({'status': 'success', 'message': 'Monitoring started'})
        else:
            return jsonify({'status': 'error', 'message': 'Failed to initialize camera'})
    else:
        return jsonify({'status': 'error', 'message': 'Monitoring already active'})

@app.route('/stop_monitoring')
@login_required
def stop_monitoring():
    """Stop heart rate monitoring"""
    global monitoring_active
    
    if monitoring_active:
        monitoring_active = False
        release_camera()
        logger.info("Heart rate monitoring stopped")
        
        # Save session results
        if current_user.is_authenticated and heart_rates:
            avg_hr = np.mean(heart_rates)
            analysis_record = AnalysisResult(
                user_id=current_user.id,
                analysis_type='realtime',
                results={
                    'average_hr': avg_hr,
                    'min_hr': np.min(heart_rates),
                    'max_hr': np.max(heart_rates),
                    'duration_seconds': len(heart_rates) * 0.5,  # Approximate
                    'total_measurements': len(heart_rates)
                }
            )
            db.session.add(analysis_record)
            db.session.commit()
        
        return jsonify({'status': 'success', 'message': 'Monitoring stopped'})
    else:
        return jsonify({'status': 'error', 'message': 'Monitoring not active'})

@app.route('/get_hr_data')
@login_required
def get_hr_data():
    """Get current heart rate data"""
    global current_hr, heart_rates, signal_buffer
    
    signal_quality = 0
    if len(signal_buffer) > 0:
        signal_quality = min(100, (len(signal_buffer) / 150) * 100)
    
    return jsonify({
        'current_hr': float(current_hr) if current_hr > 0 else None,
        'signal_quality': signal_quality,
        'total_measurements': len(heart_rates),
        'min_hr': float(np.min(heart_rates)) if heart_rates else None,
        'max_hr': float(np.max(heart_rates)) if heart_rates else None,
        'avg_hr': float(np.mean(heart_rates)) if heart_rates else None,
        'buffer_size': len(signal_buffer)
    })


def init_db():
    with app.app_context():
        db.create_all()
        logger.info("Database initialized")

# Initialize database when app starts
with app.app_context():
    init_db()

if __name__ == '__main__':
    app.run(debug=True, host='0.0.0.0', port=5000, threaded=True)