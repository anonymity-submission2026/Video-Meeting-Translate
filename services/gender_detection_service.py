import os
import numpy as np
import librosa
from typing import Dict, List, Any, Optional
import warnings
warnings.filterwarnings("ignore")


class GenderDetectionService:
    """
    A class to detect speaker gender from audio samples using acoustic features.
    Uses fundamental frequency (F0) analysis and spectral characteristics.
    """

    def __init__(self, samples_dir: str = "_data/output/samples"):
        """
        Initialize the gender detection service.
        
        Args:
            samples_dir (str): Directory containing speaker audio samples
        """
        self.samples_dir = samples_dir
        
        # Gender classification thresholds (empirically determined)
        self.f0_threshold = 232  # Hz - adjusted boundary between male/female voices  
        self.spectral_centroid_threshold = 2100  # Hz
        
    def extract_acoustic_features(self, audio_path: str) -> Dict[str, float]:
        """
        Extract acoustic features from audio file for gender classification.
        
        Args:
            audio_path (str): Path to the audio file
            
        Returns:
            Dict[str, float]: Dictionary of acoustic features
        """
        try:
            # Load audio file
            y, sr = librosa.load(audio_path, sr=None)
            
            # Extract fundamental frequency (F0)
            f0 = librosa.yin(y, fmin=50, fmax=400)
            f0_valid = f0[f0 > 0]  # Remove unvoiced frames
            
            # Extract spectral features
            spectral_centroids = librosa.feature.spectral_centroid(y=y, sr=sr)[0]
            spectral_rolloff = librosa.feature.spectral_rolloff(y=y, sr=sr)[0]
            zero_crossing_rate = librosa.feature.zero_crossing_rate(y)[0]
            
            # Extract MFCCs for additional spectral information
            mfccs = librosa.feature.mfcc(y=y, sr=sr, n_mfcc=13)
            
            features = {
                'f0_mean': np.mean(f0_valid) if len(f0_valid) > 0 else 0,
                'f0_std': np.std(f0_valid) if len(f0_valid) > 0 else 0,
                'f0_median': np.median(f0_valid) if len(f0_valid) > 0 else 0,
                'spectral_centroid_mean': np.mean(spectral_centroids),
                'spectral_centroid_std': np.std(spectral_centroids),
                'spectral_rolloff_mean': np.mean(spectral_rolloff),
                'zero_crossing_rate_mean': np.mean(zero_crossing_rate),
                'mfcc_mean': np.mean(mfccs, axis=1),
                'audio_duration': len(y) / sr
            }
            
            return features
            
        except Exception as e:
            print(f"    ❌ Error extracting features from {audio_path}: {e}")
            return {}

    def classify_gender(self, features: Dict[str, float]) -> Dict[str, Any]:
        """
        Classify gender based on acoustic features using rule-based approach.
        
        Args:
            features (Dict[str, float]): Acoustic features
            
        Returns:
            Dict[str, Any]: Gender classification result with confidence
        """
        if not features or features.get('f0_mean', 0) == 0:
            return {
                'gender': 'unknown',
                'confidence': 0.0,
                'reasoning': 'Insufficient acoustic features'
            }
        
        f0_mean = features['f0_mean']
        spectral_centroid = features['spectral_centroid_mean']
        
        # Score-based classification
        male_score = 0
        female_score = 0
        reasoning_parts = []
        
        # F0 (fundamental frequency) analysis
        if f0_mean < self.f0_threshold:
            male_score += 2
            reasoning_parts.append(f"Low F0 ({f0_mean:.1f}Hz)")
        else:
            female_score += 2
            reasoning_parts.append(f"High F0 ({f0_mean:.1f}Hz)")
        
        # Spectral centroid analysis
        if spectral_centroid < self.spectral_centroid_threshold:
            female_score += 1
            reasoning_parts.append(f"Low spectral centroid ({spectral_centroid:.1f}Hz)")
        else:
            male_score += 1
            reasoning_parts.append(f"High spectral centroid ({spectral_centroid:.1f}Hz)")
        
        # Additional heuristics
        spectral_rolloff = features.get('spectral_rolloff_mean', 0)
        if spectral_rolloff < 2500:
            male_score += 1
            reasoning_parts.append(f"Low rolloff ({spectral_rolloff:.1f}Hz)")
        else:
            female_score += 1
            reasoning_parts.append(f"High rolloff ({spectral_rolloff:.1f}Hz)")
            
        # Determine final classification (with F0 tie-breaker)
        total_score = male_score + female_score
        if male_score > female_score:
            gender = 'male'
            confidence = male_score / total_score
        elif female_score > male_score:
            gender = 'female'
            confidence = female_score / total_score
        else:
            # Tie: use F0 as tie-breaker near threshold
            if abs(f0_mean - self.f0_threshold) <= 15:
                gender = 'male' if f0_mean < self.f0_threshold else 'female'
                confidence = 0.6
            else:
                gender = 'male' if f0_mean < self.f0_threshold else 'female'
                confidence = 0.6
        
        return {
            'gender': gender,
            'confidence': confidence,
            'reasoning': '; '.join(reasoning_parts),
            'f0_mean': f0_mean,
            'spectral_centroid': spectral_centroid
        }

    def detect_speaker_gender(self, speaker: str) -> Dict[str, Any]:
        """
        Detect gender for a specific speaker using their audio sample.
        
        Args:
            speaker (str): Speaker name (e.g., "Speaker 1", "Speaker 2")
            
        Returns:
            Dict[str, Any]: Gender detection result
        """
        try:
            # Extract speaker number from "Speaker X" format
            speaker_parts = speaker.split()
            if len(speaker_parts) < 2:
                return {
                    'gender': 'unknown',
                    'confidence': 0.0,
                    'error': f"Invalid speaker format: '{speaker}'"
                }
            
            speaker_num = speaker_parts[-1]
            sample_filename = f"speaker_{speaker_num}_sample.wav"
            sample_path = os.path.join(self.samples_dir, sample_filename)
            
            if not os.path.exists(sample_path):
                return {
                    'gender': 'unknown',
                    'confidence': 0.0,
                    'error': f"Speaker sample not found: {sample_path}"
                }
            
            print(f"    Analyzing gender for {speaker}...")
            
            # Extract acoustic features
            features = self.extract_acoustic_features(sample_path)
            
            if not features:
                return {
                    'gender': 'unknown',
                    'confidence': 0.0,
                    'error': 'Failed to extract acoustic features'
                }
            
            # Classify gender
            result = self.classify_gender(features)
            
            print(f"    ✅ {speaker}: {result['gender']} (confidence: {result['confidence']:.2%})")
            print(f"       Reasoning: {result['reasoning']}")
            
            return result
            
        except Exception as e:
            print(f"    ❌ Error detecting gender for {speaker}: {e}")
            return {
                'gender': 'unknown',
                'confidence': 0.0,
                'error': str(e)
            }

    def analyze_all_speakers(self, transcription_data: Dict[str, Any]) -> Dict[str, Dict[str, Any]]:
        """
        Analyze gender for all speakers in the transcription data.
        
        Args:
            transcription_data (Dict[str, Any]): Transcription data with speakers
            
        Returns:
            Dict[str, Dict[str, Any]]: Gender analysis results for each speaker
        """
        segments = transcription_data.get("transcription_results", [])
        unique_speakers = set(segment.get("speaker") for segment in segments if segment.get("speaker"))
        
        if not unique_speakers:
            print("⚠️  No speakers found in transcription data")
            return {}
        
        print(f"\n🔍 Analyzing gender for {len(unique_speakers)} speakers...")
        
        gender_results = {}
        for speaker in sorted(unique_speakers):
            result = self.detect_speaker_gender(speaker)
            gender_results[speaker] = result
        
        # Print summary
        print(f"\n📊 Gender Analysis Summary:")
        for speaker, result in gender_results.items():
            gender = result.get('gender', 'unknown')
            confidence = result.get('confidence', 0.0)
            if gender != 'unknown':
                print(f"   {speaker}: {gender} ({confidence:.1%} confidence)")
            else:
                error = result.get('error', 'Unknown error')
                print(f"   {speaker}: {gender} - {error}")
        
        return gender_results
