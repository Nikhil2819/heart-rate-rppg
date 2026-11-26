import numpy as np
from scipy import signal
from scipy.fft import fft, fftfreq
import matplotlib.pyplot as plt

class HeartRateCalculator:
    def __init__(self, fps=30):
        self.fps = fps
        
    def extract_ppg_signal(self, roi):
        """
        Extract PPG signal from ROI using green channel (strongest signal)
        Based on research: Green channel contains the strongest pulsatile signal
        """
        # Convert to different color spaces for robust signal extraction
        green_channel = roi[:, :, 1]  # Green channel in BGR
        
        # Alternative: Use CHROM method (more robust)
        r_channel = roi[:, :, 2].mean()
        g_channel = roi[:, :, 1].mean()
        b_channel = roi[:, :, 0].mean()
        
        # Simple green channel method (you can switch to CHROM/POS for better accuracy)
        signal_value = g_channel
        
        return signal_value
    
    def calculate_heart_rate(self, signal_buffer):
        """Calculate heart rate from signal buffer using FFT"""
        if len(signal_buffer) < 10:
            return None
        
        signal_array = np.array(signal_buffer)
        
        # Preprocessing
        signal_processed = self.preprocess_signal(signal_array)
        
        # Method 1: FFT-based frequency analysis
        hr_fft = self.fft_heart_rate(signal_processed)
        
        # Method 2: Peak detection in time domain
        hr_peaks = self.peak_detection_heart_rate(signal_processed)
        
        # Combine methods for robustness
        if hr_fft is not None and hr_peaks is not None:
            # Weighted average favoring FFT
            final_hr = 0.7 * hr_fft + 0.3 * hr_peaks
        elif hr_fft is not None:
            final_hr = hr_fft
        elif hr_peaks is not None:
            final_hr = hr_peaks
        else:
            return None
        
        return final_hr
    
    def preprocess_signal(self, signal_array):
        """Preprocess the raw PPG signal"""
        # Detrend the signal
        signal_detrended = signal.detrend(signal_array)
        
        # Bandpass filter (0.8 Hz to 3.0 Hz ≈ 48-180 BPM)
        nyquist = self.fps / 2
        low_cutoff = 0.8 / nyquist
        high_cutoff = 3.0 / nyquist
        
        if low_cutoff < 1 and high_cutoff < 1:
            b, a = signal.butter(3, [low_cutoff, high_cutoff], btype='band')
            signal_filtered = signal.filtfilt(b, a, signal_detrended)
        else:
            signal_filtered = signal_detrended
        
        # Normalize
        if np.std(signal_filtered) > 0:
            signal_normalized = (signal_filtered - np.mean(signal_filtered)) / np.std(signal_filtered)
        else:
            signal_normalized = signal_filtered
            
        return signal_normalized
    
    def fft_heart_rate(self, signal_processed):
        """Calculate heart rate using FFT"""
        n = len(signal_processed)
        
        # Apply Hanning window to reduce spectral leakage
        window = np.hanning(n)
        signal_windowed = signal_processed * window
        
        # Compute FFT
        fft_values = fft(signal_windowed)
        frequencies = fftfreq(n, 1/self.fps)
        
        # Consider only positive frequencies
        positive_freq_idx = frequencies > 0
        frequencies = frequencies[positive_freq_idx]
        fft_values = np.abs(fft_values[positive_freq_idx])
        
        # Focus on human heart rate range (0.8-3.0 Hz = 48-180 BPM)
        hr_mask = (frequencies >= 0.8) & (frequencies <= 3.0)
        
        if np.sum(hr_mask) == 0:
            return None
        
        hr_frequencies = frequencies[hr_mask]
        hr_fft_values = fft_values[hr_mask]
        
        # Find dominant frequency
        if len(hr_fft_values) > 0:
            peak_idx = np.argmax(hr_fft_values)
            peak_frequency = hr_frequencies[peak_idx]
            heart_rate = peak_frequency * 60  # Convert to BPM
            
            # Quality check: ensure prominent peak
            if hr_fft_values[peak_idx] > np.mean(hr_fft_values) * 1.5:
                return heart_rate
        
        return None
    
    def peak_detection_heart_rate(self, signal_processed):
        """Calculate heart rate using peak detection in time domain"""
        # Find peaks in the processed signal
        peaks, properties = signal.find_peaks(signal_processed, 
                                            height=np.std(signal_processed),
                                            distance=self.fps/2)  # At least 0.5 seconds between peaks
        
        if len(peaks) >= 2:
            # Calculate average time between peaks
            peak_intervals = np.diff(peaks) / self.fps  # Convert to seconds
            avg_interval = np.mean(peak_intervals)
            
            if avg_interval > 0:
                heart_rate = 60 / avg_interval  # Convert to BPM
                return heart_rate
        
        return None
    
    def plot_signal_analysis(self, signal_buffer, heart_rate):
        """Plot signal analysis for debugging"""
        plt.figure(figsize=(12, 8))
        
        # Raw signal
        plt.subplot(2, 2, 1)
        plt.plot(signal_buffer)
        plt.title('Raw PPG Signal')
        plt.xlabel('Frame')
        plt.ylabel('Intensity')
        
        # Processed signal
        processed_signal = self.preprocess_signal(np.array(signal_buffer))
        plt.subplot(2, 2, 2)
        plt.plot(processed_signal)
        plt.title('Processed PPG Signal')
        plt.xlabel('Frame')
        plt.ylabel('Normalized Intensity')
        
        # Frequency spectrum
        plt.subplot(2, 2, 3)
        n = len(signal_buffer)
        frequencies = fftfreq(n, 1/self.fps)
        fft_values = np.abs(fft(self.preprocess_signal(np.array(signal_buffer))))
        
        positive_freq_idx = frequencies > 0
        plt.plot(frequencies[positive_freq_idx] * 60, fft_values[positive_freq_idx])
        plt.axvline(x=heart_rate, color='r', linestyle='--', label=f'Detected HR: {heart_rate:.1f} BPM')
        plt.title('Frequency Spectrum')
        plt.xlabel('Heart Rate (BPM)')
        plt.ylabel('Magnitude')
        plt.legend()
        plt.xlim(40, 180)
        
        plt.tight_layout()
        plt.show()