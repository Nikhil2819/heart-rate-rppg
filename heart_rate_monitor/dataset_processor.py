import os
import numpy as np
import pandas as pd
import logging
from datetime import datetime
import sys
import matplotlib
matplotlib.use('Agg')  # Use non-interactive backend
import matplotlib.pyplot as plt
from scipy.fft import fft, fftfreq

# Set up console logging
logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(levelname)s - %(message)s',
    handlers=[logging.StreamHandler(sys.stdout)]
)
logger = logging.getLogger(__name__)

# Define absolute paths for your system
DATASET_PATH = r'C:\Users\Dell\Downloads\heart_rate_web_app\DATASET_1'
SCRIPT_PATH = r'C:\Users\Dell\Downloads\heart_rate_web_app\heart_rate_monitor'

def print_section(title):
    """Helper function to print section headers"""
    print("\n" + "="*70)
    print(f" {title}")
    print("="*70)

def debug_dataset_structure(root_folder=DATASET_PATH):
    """Debug function to understand dataset structure"""
    print_section("DATASET STRUCTURE ANALYSIS")
    
    # Check if root folder exists
    print(f"📁 Checking root folder: {root_folder}")
    print(f"   Current working directory: {os.getcwd()}")
    print(f"   Absolute path: {os.path.abspath(root_folder)}")
    
    if not os.path.exists(root_folder):
        print(f"❌ ERROR: Root folder not found!")
        print(f"   Please check the path: {root_folder}")
        return False
    
    print("✅ Root folder exists")
    
    # List all contents
    print(f"\n📋 Contents of root folder:")
    try:
        all_items = os.listdir(root_folder)
        for i, item in enumerate(all_items):
            item_path = os.path.join(root_folder, item)
            if os.path.isdir(item_path):
                print(f"   {i+1:2d}. 📁 {item}/")
            else:
                print(f"   {i+1:2d}. 📄 {item}")
    except Exception as e:
        print(f"❌ Error listing directory: {e}")
        return False
    
    # Look for subject directories
    print(f"\n🔍 Looking for subject directories:")
    gt_dirs = [d for d in all_items 
              if os.path.isdir(os.path.join(root_folder, d)) and '-gt' in d]
    
    if not gt_dirs:
        print("⚠️  No subject directories found with '-gt' in name")
        print("   Trying to find any directories...")
        all_dirs = [d for d in all_items if os.path.isdir(os.path.join(root_folder, d))]
        gt_dirs = all_dirs
    
    print(f"✅ Found {len(gt_dirs)} subject directories: {gt_dirs}")
    
    return gt_dirs

def process_ubfc_dataset(root_folder=DATASET_PATH):
    """
    Process UBFC dataset to test and validate heart rate algorithms
    Updated for folder structure: 5-gt, 6-gt, etc.
    """
    print_section("STARTING UBFC DATASET PROCESSING")
    print(f"Processing dataset from: {root_folder}")

    # Get list of gt directories
    try:
        all_entries = os.listdir(root_folder)
        # Filter for directories ending with '-gt'
        gt_dirs = [d for d in all_entries 
                  if os.path.isdir(os.path.join(root_folder, d)) and '-gt' in d]
        gt_dirs.sort(key=lambda x: int(x.split('-')[0]))  # Sort by number
    except FileNotFoundError:
        error_msg = f"Error: Dataset root folder '{root_folder}' not found."
        print(f"❌ {error_msg}")
        return {
            'summary': {},
            'subjects': [],
            'subject_results': [],  # Add this for frontend compatibility
            'timestamp': datetime.now().isoformat(),
            'status': 'error',
            'error': error_msg
        }

    if not gt_dirs:
        error_msg = f"No gt directories found in '{root_folder}'."
        print(f"❌ {error_msg}")
        print("Expected folders: 5-gt, 6-gt, 7-gt, 8-gt, 10-gt, 11-gt, 12-gt")
        return {
            'summary': {},
            'subjects': [],
            'subject_results': [],  # Add this for frontend compatibility
            'timestamp': datetime.now().isoformat(),
            'status': 'error',
            'error': error_msg
        }

    # Try to import heart rate calculator
    print("🔄 Importing HeartRateCalculator...")
    try:
        sys.path.append(SCRIPT_PATH)
        from heart_rate_calculator import HeartRateCalculator
        hr_calculator = HeartRateCalculator(fps=30)
        print("✅ HeartRateCalculator imported successfully")
    except ImportError as e:
        print(f"❌ Could not import HeartRateCalculator: {e}")
        print("Using fallback FFT-based calculation")
        hr_calculator = None

    results = []
    
    print(f"Found {len(gt_dirs)} subject folders: {gt_dirs}")
    
    # Iterate through all gt directories
    for i, dir_name in enumerate(gt_dirs):
        vid_folder = os.path.join(root_folder, dir_name)
        print(f"\n--- Processing folder {i+1}/{len(gt_dirs)}: {dir_name} ---")

        # Load ground truth
        gt_trace, gt_time, gt_hr = load_ground_truth(vid_folder)
        
        if gt_trace is not None and gt_hr is not None:
            avg_gt_hr = np.mean(gt_hr)
            print(f"  Ground Truth HR: {avg_gt_hr:.1f} BPM")
            print(f"  Signal length: {len(gt_trace)} samples")
            print(f"  Duration: {gt_time[-1]:.1f} seconds")
            
            # Test our algorithm on the ground truth signal
            if hr_calculator:
                print(f"  Calculating HR using HeartRateCalculator...")
                estimated_hr = hr_calculator.calculate_heart_rate(gt_trace)
            else:
                print(f"  Calculating HR using FFT fallback...")
                estimated_hr = fallback_heart_rate_calculation(gt_trace)
            
            if estimated_hr is not None:
                error = abs(estimated_hr - avg_gt_hr)
                accuracy = max(0, 100 - (error / avg_gt_hr * 100)) if avg_gt_hr > 0 else 0
                print(f"  Estimated HR: {estimated_hr:.1f} BPM")
                print(f"  Error: {error:.1f} BPM")
                print(f"  Accuracy: {accuracy:.1f}%")
                
                results.append({
                    'subject': dir_name,
                    'ground_truth': avg_gt_hr,
                    'estimated': estimated_hr,
                    'error': error,
                    'accuracy': accuracy,
                    'signal_length': len(gt_trace),
                    'duration': gt_time[-1],
                    'plot_filename': f"{dir_name}_analysis.png"  # Add plot filename
                })
                
                # Plot comparison (save to file instead of showing)
                plot_ground_truth_comparison(gt_trace, gt_time, gt_hr, estimated_hr, dir_name)
            else:
                print("  ❌ Could not estimate HR from signal")
                results.append({
                    'subject': dir_name,
                    'ground_truth': avg_gt_hr,
                    'estimated': None,
                    'error': None,
                    'accuracy': None,
                    'signal_length': len(gt_trace),
                    'duration': gt_time[-1],
                    'plot_filename': None
                })
        else:
            print(f"  ❌ Could not load ground truth data for {dir_name}")
            results.append({
                'subject': dir_name,
                'ground_truth': None,
                'estimated': None,
                'error': None,
                'accuracy': None,
                'signal_length': 0,
                'duration': 0,
                'plot_filename': None
            })
    
    # Print summary results
    if results:
        print_summary(results)
    
    # Return structured results for web display
    return create_web_results(results, gt_dirs)

def load_ground_truth(vid_folder):
    """Load ground truth data from gtdump.xmp file"""
    gt_trace = None
    gt_time = None
    gt_hr = None
    
    gt_file = os.path.join(vid_folder, 'gtdump.xmp')
    print(f"  Looking for ground truth file: {gt_file}")
    
    if os.path.exists(gt_file):
        try:
            print(f"  Reading ground truth file: {gt_file}")
            
            # Read the file and split by commas
            with open(gt_file, 'r') as f:
                lines = f.readlines()
            
            print(f"  Read {len(lines)} lines from file")
            
            # Parse each line by splitting commas
            data = []
            valid_lines = 0
            for line_num, line in enumerate(lines):
                line = line.strip()
                if line:
                    parts = line.split(',')
                    if len(parts) >= 4:
                        try:
                            # Convert to floats
                            row = [float(x) for x in parts[:4]]
                            data.append(row)
                            valid_lines += 1
                        except ValueError as e:
                            print(f"    Warning: Could not parse line {line_num}: {line} - {e}")
                            continue
                    else:
                        print(f"    Warning: Line {line_num} has only {len(parts)} parts: {line}")
            
            print(f"  Successfully parsed {valid_lines} valid lines")
            
            if data:
                data = np.array(data)
                print(f"  Created data array with shape: {data.shape}")
                
                # DATASET_1 format:
                # Column 1: Timestep (ms)
                # Column 2: Heart rate (HR)
                # Column 3: SpO2
                # Column 4: PPG signal
                
                gt_time = data[:, 0] / 1000  # Convert ms to seconds
                gt_hr = data[:, 1]           # Heart rate
                gt_trace = data[:, 3]        # PPG signal
                
                print(f"  Extracted data:")
                print(f"    Time: {len(gt_time)} samples, range: {gt_time[0]:.1f}s to {gt_time[-1]:.1f}s")
                print(f"    HR: {len(gt_hr)} samples, range: {np.min(gt_hr):.1f} - {np.max(gt_hr):.1f} BPM")
                print(f"    PPG: {len(gt_trace)} samples")
                
                # Normalize the PPG signal
                if len(gt_trace) > 0:
                    gt_trace = (gt_trace - np.mean(gt_trace)) / np.std(gt_trace)
                    print(f"    Normalized PPG signal (mean=0, std=1)")
                
                print(f"  Average HR: {np.mean(gt_hr):.1f} BPM")
                
            else:
                print(f"  ❌ No valid data found in file")
                
        except Exception as e:
            print(f"  ❌ Error reading {gt_file}: {e}")
            import traceback
            print(f"  Traceback: {traceback.format_exc()}")
    else:
        print(f"  ❌ Ground truth file not found: {gt_file}")
        # List what files are in the directory
        try:
            files_in_dir = os.listdir(vid_folder)
            print(f"  Files in directory: {files_in_dir}")
        except Exception as dir_error:
            print(f"  Could not list directory contents: {dir_error}")
    
    return gt_trace, gt_time, gt_hr

def fallback_heart_rate_calculation(signal):
    """Fallback heart rate calculation using FFT"""
    if signal is None or len(signal) == 0:
        print("  ❌ No signal data for FFT calculation")
        return None
    
    try:
        print("  🔄 Performing FFT analysis...")
        # Simple FFT-based heart rate estimation
        # Assuming 30Hz sampling rate for ground truth signals
        Fs = 30
        n = len(signal)
        
        print(f"    Signal length: {n} samples")
        print(f"    Sampling rate: {Fs} Hz")
        
        # Apply FFT
        fft_result = fft(signal)
        frequencies = fftfreq(n, 1/Fs)
        
        # Get magnitude and focus on positive frequencies
        magnitude = np.abs(fft_result[:n//2])
        positive_freq = frequencies[:n//2]
        
        print(f"    FFT computed, analyzing frequencies...")
        
        # Focus on typical heart rate frequencies (0.5 Hz to 4 Hz = 30 BPM to 240 BPM)
        hr_mask = (positive_freq >= 0.5) & (positive_freq <= 4.0)
        hr_frequencies = positive_freq[hr_mask]
        hr_magnitude = magnitude[hr_mask]
        
        print(f"    Found {len(hr_frequencies)} frequencies in HR range")
        
        if len(hr_magnitude) > 0:
            # Find peak frequency
            peak_idx = np.argmax(hr_magnitude)
            peak_freq = hr_frequencies[peak_idx]
            peak_magnitude = hr_magnitude[peak_idx]
            
            # Convert to BPM
            estimated_hr = peak_freq * 60
            
            print(f"    Peak frequency: {peak_freq:.2f} Hz")
            print(f"    Peak magnitude: {peak_magnitude:.2f}")
            print(f"    Estimated HR: {estimated_hr:.1f} BPM")
            
            return estimated_hr
        else:
            print(f"    ❌ No valid frequencies found in HR range (0.5-4.0 Hz)")
            print(f"    Available frequencies: {positive_freq[:10]}...")  # Show first 10
            
    except Exception as e:
        print(f"    ❌ Error in FFT calculation: {e}")
        import traceback
        print(f"    Traceback: {traceback.format_exc()}")
    
    return None

def plot_ground_truth_comparison(gt_trace, gt_time, gt_hr, estimated_hr, dir_name):
    """Plot ground truth vs estimated heart rate and save to file"""
    try:
        print(f"  📊 Creating analysis plot...")
        plt.figure(figsize=(15, 10))
        
        # Plot 1: PPG signal
        plt.subplot(2, 2, 1)
        plt.plot(gt_time, gt_trace, 'b-', alpha=0.7)
        plt.title(f'PPG Signal - {dir_name}')
        plt.xlabel('Time (seconds)')
        plt.ylabel('Normalized Amplitude')
        plt.grid(True, alpha=0.3)
        
        # Plot 2: Heart rate over time
        plt.subplot(2, 2, 2)
        plt.plot(gt_time, gt_hr, 'g-', linewidth=2)
        plt.title(f'Heart Rate Over Time - {dir_name}')
        plt.xlabel('Time (seconds)')
        plt.ylabel('Heart Rate (BPM)')
        plt.grid(True, alpha=0.3)
        
        # Plot 3: HR comparison
        plt.subplot(2, 2, 3)
        if estimated_hr is not None:
            bars = plt.bar(['Ground Truth', 'Estimated'], 
                          [np.mean(gt_hr), estimated_hr], 
                          color=['green', 'blue'], alpha=0.7)
            plt.title('Heart Rate Comparison')
            plt.ylabel('Heart Rate (BPM)')
            
            # Add value labels on bars
            for bar in bars:
                height = bar.get_height()
                plt.text(bar.get_x() + bar.get_width()/2., height,
                        f'{height:.1f} BPM',
                        ha='center', va='bottom')
        else:
            plt.text(0.5, 0.5, 'No HR estimation available', 
                    ha='center', va='center', transform=plt.gca().transAxes)
            plt.title('Heart Rate Comparison - No Data')
        
        # Plot 4: Signal spectrum
        plt.subplot(2, 2, 4)
        n = len(gt_trace)
        sampling_rate = n / gt_time[-1]  # Calculate actual sampling rate
        yf = fft(gt_trace)
        xf = fftfreq(n, 1 / sampling_rate)
        
        # Only plot positive frequencies
        positive_freq = xf > 0
        plt.plot(xf[positive_freq] * 60, np.abs(yf[positive_freq]), 'r-')
        plt.title('Frequency Spectrum')
        plt.xlabel('Heart Rate (BPM)')
        plt.ylabel('Magnitude')
        plt.grid(True, alpha=0.3)
        plt.xlim(40, 180)  # Typical HR range
        
        plt.tight_layout()
        
        # Save plot instead of showing
        plot_filename = f"{dir_name}_analysis.png"
        plt.savefig(plot_filename, dpi=150, bbox_inches='tight')
        plt.close()
        
        print(f"  ✅ Analysis plot saved as: {plot_filename}")
        
    except Exception as e:
        print(f"  ❌ Error creating plot: {e}")

def print_summary(results):
    """Print summary of all results"""
    print("\n" + "="*60)
    print("SUMMARY RESULTS")
    print("="*60)
    
    valid_results = [r for r in results if r['estimated'] is not None]
    
    if not valid_results:
        print("❌ No valid results to display")
        return
    
    print(f"{'Subject':<10} {'GT HR':<8} {'Est HR':<8} {'Error':<8} {'Accuracy':<10}")
    print("-" * 50)
    
    for result in valid_results:
        print(f"{result['subject']:<10} {result['ground_truth']:<8.1f} "
              f"{result['estimated']:<8.1f} {result['error']:<8.1f} "
              f"{result['accuracy']:<10.1f}%")
    
    # Calculate overall statistics
    errors = [r['error'] for r in valid_results]
    accuracies = [r['accuracy'] for r in valid_results]
    gt_hrs = [r['ground_truth'] for r in valid_results]
    est_hrs = [r['estimated'] for r in valid_results]
    
    print("-" * 50)
    print(f"{'Average':<10} {np.mean(gt_hrs):<8.1f} {np.mean(est_hrs):<8.1f} "
          f"{np.mean(errors):<8.1f} {np.mean(accuracies):<10.1f}%")
    print(f"{'Std Dev':<10} {np.std(gt_hrs):<8.1f} {np.std(est_hrs):<8.1f} "
          f"{np.std(errors):<8.1f} {np.std(accuracies):<10.1f}%")
    
    print("=" * 60)
    print(f"Overall Performance:")
    print(f"  Successful analyses: {len(valid_results)}/{len(results)}")
    print(f"  Average Accuracy: {np.mean(accuracies):.1f}%")
    print(f"  Average Error: {np.mean(errors):.1f} BPM")
    print(f"  Best Accuracy: {np.max(accuracies):.1f}%")
    print(f"  Worst Accuracy: {np.min(accuracies):.1f}%")

def create_web_results(results, gt_dirs):
    """Create structured results for web display"""
    print("🔄 Creating web results structure...")
    
    web_results = {
        'summary': {},
        'subjects': [],
        'subject_results': [],  # Add this for frontend compatibility
        'timestamp': datetime.now().isoformat(),
        'status': 'completed'
    }
    
    valid_results = [r for r in results if r['estimated'] is not None]
    
    print(f"  Valid results: {len(valid_results)}/{len(results)}")
    
    if valid_results:
        errors = [r['error'] for r in valid_results]
        accuracies = [r['accuracy'] for r in valid_results]
        gt_hrs = [r['ground_truth'] for r in valid_results]
        est_hrs = [r['estimated'] for r in valid_results]
        
        web_results['summary'] = {
            'total_subjects': len(gt_dirs),
            'successful_analyses': len(valid_results),
            'failed_analyses': len(gt_dirs) - len(valid_results),
            'average_ground_truth_hr': float(np.mean(gt_hrs)),
            'average_estimated_hr': float(np.mean(est_hrs)),
            'average_error': float(np.mean(errors)),
            'std_error': float(np.std(errors)),
            'average_accuracy': float(np.mean(accuracies)),
            'std_accuracy': float(np.std(accuracies)),
            'min_accuracy': float(np.min(accuracies)),
            'max_accuracy': float(np.max(accuracies)),
            'min_error': float(np.min(errors)),
            'max_error': float(np.max(errors))
        }
        
        print("  ✅ Created summary with valid results")
    else:
        web_results['summary'] = {
            'total_subjects': len(gt_dirs),
            'successful_analyses': 0,
            'failed_analyses': len(gt_dirs),
            'average_ground_truth_hr': 0,
            'average_estimated_hr': 0,
            'average_error': 0,
            'std_error': 0,
            'average_accuracy': 0,
            'std_accuracy': 0,
            'min_accuracy': 0,
            'max_accuracy': 0,
            'min_error': 0,
            'max_error': 0
        }
        print("  ⚠️ Created summary with no valid results")
    
    # Convert results to subject format for web
    for result in results:
        subject_data = {
            'subject': result['subject'],
            'ground_truth_hr': float(result['ground_truth']) if result['ground_truth'] is not None else None,
            'estimated_hr': float(result['estimated']) if result['estimated'] is not None else None,
            'error': float(result['error']) if result['error'] is not None else None,
            'accuracy': float(result['accuracy']) if result['accuracy'] is not None else None,
            'signal_length': result['signal_length'],
            'duration': float(result['duration']) if result['duration'] is not None else 0,
            'plot_filename': result.get('plot_filename'),
            'status': 'processed' if result['estimated'] is not None else 'estimation_failed'
        }
        web_results['subjects'].append(subject_data)
        web_results['subject_results'].append(subject_data)  # Add to both for compatibility
    
    print("✅ Web results structure created successfully")
    return web_results

# For backward compatibility with web app
def load_ground_truth_single_file(gt_file_path, subject_name):
    """Compatibility function for web app"""
    vid_folder = os.path.dirname(gt_file_path)
    return load_ground_truth(vid_folder)

if __name__ == "__main__":
    print_section("UBFC DATASET PROCESSOR - CONSOLE MODE")
    
    print(f"Script location: {SCRIPT_PATH}")
    print(f"Dataset location: {DATASET_PATH}")
    print(f"Current working directory: {os.getcwd()}")
    
    # Check if dataset exists
    if not os.path.exists(DATASET_PATH):
        print(f"❌ ERROR: Dataset path does not exist: {DATASET_PATH}")
        print(f"Please check the path and update the DATASET_PATH variable in the script.")
        sys.exit(1)
    
    # Run the analysis
    results = process_ubfc_dataset(DATASET_PATH)
    
    print_section("FINAL RESULTS")
    print(f"Status: {results.get('status', 'unknown')}")
    
    if results.get('status') == 'completed':
        summary = results.get('summary', {})
        print(f"Successfully processed {summary.get('successful_analyses', 0)}/{summary.get('total_subjects', 0)} subjects")
        if summary.get('successful_analyses', 0) > 0:
            print(f"Average accuracy: {summary.get('average_accuracy', 0):.1f}%")
            print(f"Average error: {summary.get('average_error', 0):.1f} BPM")
    else:
        print(f"Error: {results.get('error', 'Unknown error')}")