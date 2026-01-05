import os
import json
import subprocess
from pathlib import Path
from typing import Dict, List, Any
import tempfile


class SpeakerSample:
    """
    A class to extract audio samples for each speaker from transcription data.
    Uses FFMPEG to extract 10-second samples based on speaker timing information.
    """

    def __init__(self, samples_output_dir: str = "_data/output/samples"):
        """
        Initialize the SpeakerSample class.
        
        Args:
            samples_output_dir (str): Directory where speaker samples will be saved
        """
        self.samples_output_dir = samples_output_dir
        os.makedirs(self.samples_output_dir, exist_ok=True)

    def load_transcription_data(self, json_path: str) -> Dict[str, Any]:
        """
        Load transcription data from JSON file.
        
        Args:
            json_path (str): Path to the JSON transcription file
            
        Returns:
            Dict[str, Any]: Loaded transcription data
        """
        try:
            with open(json_path, 'r', encoding='utf-8') as f:
                return json.load(f)
        except (FileNotFoundError, json.JSONDecodeError) as e:
            raise ValueError(f"Error loading transcription data: {e}")

    def get_speaker_segments(self, transcription_data: Dict[str, Any]) -> Dict[str, List[Dict[str, Any]]]:
        """
        Group transcription segments by speaker.
        
        Args:
            transcription_data (Dict[str, Any]): Loaded transcription data
            
        Returns:
            Dict[str, List[Dict[str, Any]]]: Segments grouped by speaker
        """
        speaker_segments = {}
        
        for segment in transcription_data["transcription_results"]:
            speaker = segment["speaker"]
            if speaker not in speaker_segments:
                speaker_segments[speaker] = []
            speaker_segments[speaker].append(segment)
        
        return speaker_segments

    def find_best_sample_segment(self, segments: List[Dict[str, Any]], target_duration: float = 10.0) -> Dict[str, Any]:
        """
        Find the best segment for sampling based on duration and confidence.
        
        Args:
            segments (List[Dict[str, Any]]): List of segments for a speaker
            target_duration (float): Target duration for the sample in seconds
            
        Returns:
            Dict[str, Any]: Best segment info with start_time, end_time, and confidence
        """
        best_segment = None
        best_score = -1
        
        for segment in segments:
            duration = segment["end_time"] - segment["start_time"]
            confidence = segment["confidence"]
            
            # Score based on confidence and how close duration is to target
            duration_score = min(duration / target_duration, 1.0)  # Favor longer segments up to target
            score = confidence * 0.7 + duration_score * 0.3
            
            if score > best_score:
                best_score = score
                best_segment = segment
        
        return best_segment

    def extract_audio_sample(self, media_path: str, start_time: float, duration: float, output_path: str):
        """
        Extract audio sample from media file using FFMPEG.
        
        Args:
            media_path (str): Path to the original media file
            start_time (float): Start time in seconds
            duration (float): Duration in seconds
            output_path (str): Path where the sample will be saved
        """
        try:
            cmd = [
                'ffmpeg',
                '-i', media_path,
                '-ss', str(start_time),      # Start time
                '-t', str(duration),         # Duration
                '-acodec', 'pcm_s16le',      # 16-bit linear PCM
                '-ar', '16000',              # 16kHz sample rate
                '-ac', '1',                  # Mono channel
                '-y',                        # Overwrite output file
                output_path
            ]
            
            subprocess.run(
                cmd,
                capture_output=True,
                text=True,
                check=True
            )
            
        except subprocess.CalledProcessError as e:
            raise RuntimeError(f"FFMPEG error extracting sample: {e.stderr}")
        except FileNotFoundError:
            raise RuntimeError("FFMPEG not found. Please install FFMPEG and add it to your PATH.")

    def create_speaker_samples(self, json_path: str, media_path: str, sample_duration: float = 10.0):
        """
        Create audio samples for each speaker from transcription data.
        
        Args:
            json_path (str): Path to the JSON transcription file
            media_path (str): Path to the original media file
            sample_duration (float): Duration of each sample in seconds
        """
        # Load transcription data
        transcription_data = self.load_transcription_data(json_path)
        media_filename = Path(media_path).stem
        
        # Group segments by speaker
        speaker_segments = self.get_speaker_segments(transcription_data)
        
        print(f"Creating speaker samples for {len(speaker_segments)} speakers...")
        
        # Create a mapping from speaker names to simple numbers
        speaker_mapping = {}
        for i, speaker in enumerate(sorted(speaker_segments.keys()), 1):
            speaker_mapping[speaker] = i
        
        for speaker, segments in speaker_segments.items():
            speaker_number = speaker_mapping[speaker]
            print(f"Processing {speaker} -> speaker_{speaker_number}...")
            
            # Find the best segment for this speaker
            best_segment = self.find_best_sample_segment(segments, sample_duration)
            
            if not best_segment:
                print(f"  Warning: No suitable segment found for {speaker}")
                continue
            
            # Calculate sample timing
            segment_duration = best_segment["end_time"] - best_segment["start_time"]
            actual_duration = min(segment_duration, sample_duration)
            
            # Create output filename
            output_filename = f"speaker_{speaker_number}_sample.wav"
            output_path = os.path.join(self.samples_output_dir, output_filename)
            
            # Extract the audio sample
            try:
                self.extract_audio_sample(
                    media_path, 
                    best_segment["start_time"], 
                    actual_duration, 
                    output_path
                )
                
                print(f"  ✅ Sample saved: {output_filename}")
                print(f"     Duration: {actual_duration:.1f}s")
                print(f"     Confidence: {best_segment['confidence']:.2%}")
                print(f"     Text preview: {best_segment['text'][:50]}...")
                
            except Exception as e:
                print(f"  ❌ Error creating sample for {speaker}: {e}")

    def process_transcription_file(self, json_path: str, input_dir: str = "_data/input"):
        """
        Process a transcription JSON file and create speaker samples.
        Automatically finds the corresponding media file.
        
        Args:
            json_path (str): Path to the JSON transcription file
            input_dir (str): Directory containing original media files
        """
        # Load transcription data to get media filename
        transcription_data = self.load_transcription_data(json_path)
        media_filename = transcription_data["media_file"]
        
        # Find the media file in input directory
        media_path = None
        for file in os.listdir(input_dir):
            if file == media_filename:
                media_path = os.path.join(input_dir, file)
                break
        
        if not media_path or not os.path.exists(media_path):
            raise FileNotFoundError(f"Original media file not found: {media_filename}")
        
        print(f"Found media file: {media_path}")
        
        # Create speaker samples
        self.create_speaker_samples(json_path, media_path)
