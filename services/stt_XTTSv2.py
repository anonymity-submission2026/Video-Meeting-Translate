import os
import json
import time
from pathlib import Path
from typing import Dict, List, Any
import soundfile as sf
import torch
from TTS.tts.configs.xtts_config import XttsConfig
from TTS.tts.models.xtts import Xtts
import warnings
warnings.filterwarnings("ignore")


class XTTSv2TextToSpeech:
    """
    A class to generate speech using XTTS-v2 locally.
    Uses local speaker samples to clone voices and reproduce dialogue.
    """

    def __init__(self, output_dir: str = "_data/output/tts"):
        """
        Initialize the local XTTS-v2 model.
        
        Args:
            output_dir (str): Directory where generated TTS files will be saved
        """
        self.output_dir = output_dir
        self.samples_dir = "_data/output/samples"
        os.makedirs(self.output_dir, exist_ok=True)
        
        # Accept CPML license for research/non-commercial use
        os.environ["COQUI_TOS_AGREED"] = "1"
        
        # Initialize XTTS model
        print("Loading XTTS model (this may take a few moments)...")
        
        try:
            # Load from HuggingFace Hub using snapshot_download
            from huggingface_hub import snapshot_download
            
            # Download the entire model repository
            print("Debug: Downloading XTTS-v2 model repository...")
            checkpoint_dir = snapshot_download(repo_id="coqui/XTTS-v2")
            print(f"Debug: checkpoint_dir = {checkpoint_dir}")
            
            if checkpoint_dir is None:
                raise ValueError("Failed to download XTTS-v2 repository - returned None")
            
            # Construct paths to required files
            config_path = os.path.join(checkpoint_dir, "config.json")
            print(f"Debug: config_path = {config_path}")
            
            # Load the config first
            print("Debug: Loading XTTS config...")
            config = XttsConfig()
            config.load_json(config_path)
            print("Debug: Config loaded successfully")
            
            # Initialize the model with loaded config
            print("Debug: Initializing model from config...")
            self.model = Xtts.init_from_config(config)
            print("Debug: Model initialized from config")
            
            # Load the model checkpoint using the directory path
            print("Debug: Loading model checkpoint...")
            self.model.load_checkpoint(
                config, 
                checkpoint_dir=checkpoint_dir,  # Pass the directory, not individual files
                eval=True,
                use_deepspeed=False
            )
            print("Debug: Model checkpoint loaded")
            
            self.device = "cuda" if torch.cuda.is_available() else "cpu"
            self.model.to(self.device)
            print(f"Using device: {self.device}")
            
            print("✅ XTTS model initialized successfully!")
            
        except Exception as e:
            print(f"❌ Error during model initialization: {e}")
            print(f"   Error type: {type(e).__name__}")
            import traceback
            traceback.print_exc()
            raise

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

    def get_speaker_sample_path(self, speaker: str) -> str:
        """
        Get the path to the speaker sample file.
        
        Args:
            speaker (str): Speaker name (e.g., "Speaker 1", "Speaker 2")
            
        Returns:
            str: Path to the speaker sample file
        """
        print(f"  Debug: Looking for sample for speaker: '{speaker}'")
        
        if not speaker:
            raise ValueError("Speaker name cannot be None or empty")
        
        if not self.samples_dir:
            raise ValueError("Samples directory is not set")
        
        print(f"  Debug: Samples directory: {self.samples_dir}")
        
        # Extract speaker number from "Speaker X" format
        speaker_parts = speaker.split()
        if len(speaker_parts) < 2:
            raise ValueError(f"Invalid speaker format: '{speaker}'. Expected format: 'Speaker X'")
        
        speaker_num = speaker_parts[-1]
        sample_filename = f"speaker_{speaker_num}_sample.wav"
        sample_path = os.path.join(self.samples_dir, sample_filename)
        
        print(f"  Debug: Looking for sample file: {sample_filename}")
        print(f"  Debug: Full sample path: {sample_path}")
        
        # List available files in samples directory for debugging
        if os.path.exists(self.samples_dir):
            available_files = os.listdir(self.samples_dir)
            print(f"  Debug: Available sample files: {available_files}")
        else:
            print(f"  Debug: Samples directory does not exist: {self.samples_dir}")
        
        if not os.path.exists(sample_path):
            raise FileNotFoundError(f"Speaker sample not found: {sample_path}")
        
        print(f"  Debug: Successfully found sample file: {sample_filename}")
        return sample_path

    def generate_speech_segment(self, text: str, speaker_sample_path: str, output_path: str, language: str = "en"):
        """
        Generate speech for a single text segment using local XTTS-v2.
        
        Args:
            text (str): Text to convert to speech
            speaker_sample_path (str): Path to the speaker's voice sample
            output_path (str): Path where the generated audio will be saved
            language (str): Language code for the model. Supported: "en", "zh-cn", "es", "fr", "de", "it", "pt", "pl", "tr", "ru", "nl", "cs", "ar", "zh", "ja", "ko", "hu"
        """
        try:
            # Validate inputs
            if not text:
                print(f"  ⚠️  Skipping empty text segment")
                return
                
            if not speaker_sample_path:
                raise ValueError("Speaker sample path cannot be None or empty")
                
            if not output_path:
                raise ValueError("Output path cannot be None or empty")
            
            # Check if speaker sample file exists
            if not os.path.exists(speaker_sample_path):
                raise FileNotFoundError(f"Speaker sample file not found: {speaker_sample_path}")
            
            # Clean the text
            cleaned_text = text.replace("@", "").replace("#", "").strip()
            
            if not cleaned_text:
                print(f"  ⚠️  Skipping empty text segment after cleaning")
                return
            
            # Map language codes to XTTS-v2 supported codes
            language_mapping = {
                "en": "en",
                "zh": "zh-cn",
                "zh-cn": "zh-cn",
                "chinese": "zh-cn",
                "es": "es",
                "fr": "fr",
                "de": "de",
                "it": "it",
                "pt": "pt",
                "pl": "pl",
                "tr": "tr",
                "ru": "ru",
                "nl": "nl",
                "cs": "cs",
                "ar": "ar",
                "ja": "ja",
                "ko": "ko",
                "hu": "hu"
            }
            
            # Get the correct language code for XTTS-v2
            xtts_language = language_mapping.get(language.lower(), "en")
            
            print(f"    Generating speech for: {cleaned_text[:50]}...")
            print(f"    Language: {language} -> {xtts_language}")
            print(f"    Using speaker sample: {os.path.basename(speaker_sample_path)}")
            print(f"    Output file: {os.path.basename(output_path)}")
            
            # Get conditioning latents
            gpt_cond_latent, speaker_embedding = self.model.get_conditioning_latents(
                audio_path=[speaker_sample_path],
                gpt_cond_len=30,
                gpt_cond_chunk_len=4,
                max_ref_length=10
            )
            
            # Generate speech using local model
            outputs = self.model.inference(
                text=cleaned_text,
                language=xtts_language,
                gpt_cond_latent=gpt_cond_latent,
                speaker_embedding=speaker_embedding,
                temperature=0.7
            )
            
            # Ensure output directory exists
            os.makedirs(os.path.dirname(output_path), exist_ok=True)
            
            # Save the generated audio
            sf.write(output_path, outputs["wav"], self.model.config.audio.output_sample_rate)
            
            print(f"    ✅ Successfully saved audio to: {os.path.basename(output_path)}")
            
        except Exception as e:
            print(f"    ❌ Error details:")
            print(f"       Text: {text[:100] if text else 'None'}")
            print(f"       Speaker sample path: {speaker_sample_path}")
            print(f"       Output path: {output_path}")
            print(f"       Error: {str(e)}")
            raise RuntimeError(f"Error generating speech segment: {e}")

    def validate_segment_lengths(self, transcription_data: Dict[str, Any], max_length: int = 250) -> Dict[str, Any]:
        """
        Validate and report on segment lengths for XTTS-v2 compatibility.
        
        Args:
            transcription_data: Loaded transcription data
            max_length: Maximum recommended character length
            
        Returns:
            Dict with validation statistics
        """
        segments = transcription_data.get("transcription_results", [])
        
        stats = {
            'total_segments': len(segments),
            'segments_over_limit': 0,
            'max_length_found': 0,
            'avg_length': 0,
            'problematic_segments': []
        }
        
        total_length = 0
        for i, segment in enumerate(segments):
            text = segment.get('text', '')
            chinese_text = segment.get('translated_text', '')
            
            # Check both English and Chinese text lengths
            en_length = len(text)
            zh_length = len(chinese_text) if chinese_text else 0
            max_segment_length = max(en_length, zh_length)
            
            total_length += max_segment_length
            stats['max_length_found'] = max(stats['max_length_found'], max_segment_length)
            
            if max_segment_length > max_length:
                stats['segments_over_limit'] += 1
                stats['problematic_segments'].append({
                    'index': i,
                    'speaker': segment.get('speaker'),
                    'en_length': en_length,
                    'zh_length': zh_length,
                    'text_preview': text[:50] + '...' if len(text) > 50 else text
                })
        
        stats['avg_length'] = total_length / len(segments) if segments else 0
        
        return stats

    def create_dialogue_tts(self, json_path: str, language: str = "en"):
        """
        Create TTS audio files for the entire dialogue from transcription data.
        Enhanced with segment length validation.
        """
        # Load transcription data
        transcription_data = self.load_transcription_data(json_path)
        
        # Validate segment lengths
        validation_stats = self.validate_segment_lengths(transcription_data)
        print(f"\n📊 Segment Length Analysis:")
        print(f"   Total segments: {validation_stats['total_segments']}")
        print(f"   Average length: {validation_stats['avg_length']:.1f} characters")
        print(f"   Maximum length: {validation_stats['max_length_found']} characters")
        print(f"   Segments over 200 chars: {validation_stats['segments_over_limit']}")
        
        if validation_stats['segments_over_limit'] > 0:
            print(f"   ⚠️  Warning: {validation_stats['segments_over_limit']} segments may be too long for optimal TTS")
            print(f"   Consider using shorter max_segment_length in STT configuration")
        
        # Robustly derive the media filename – fall back to the JSON filename when the field is missing or null
        raw_media_path = transcription_data.get("media_file")
        print(f"Debug: raw_media_path from JSON: {raw_media_path}")
        
        if not raw_media_path:
            # The JSON may have been modified manually or generated by a different version; fall back gracefully.
            raw_media_path = Path(json_path).stem
            print(f"Debug: Using fallback raw_media_path: {raw_media_path}")

        try:
            if raw_media_path is None:
                print("Debug: raw_media_path is None, using 'media' as fallback")
                media_filename = "media"
            else:
                media_filename = Path(raw_media_path).stem
                print(f"Debug: media_filename derived: {media_filename}")
        except (TypeError, Exception) as e:
            # Handle unexpected NoneType or non-path values gracefully
            print(f"Debug: Exception deriving media_filename: {e}")
            media_filename = str(raw_media_path) if raw_media_path is not None else "media"
            print(f"Debug: Using fallback media_filename: {media_filename}")
        
        # Ensure media_filename is not None or empty
        if not media_filename:
            media_filename = "media"
            print(f"Debug: Empty media_filename, using 'media' as final fallback")
        
        # Get transcription segments
        segments = transcription_data.get("transcription_results", [])
        
        if not segments:
            print("Warning: No transcription segments found in JSON file")
            return
        
        print(f"Generating TTS for {len(segments)} dialogue segments...")
        
        # Process each segment in order
        for i, segment in enumerate(segments, 1):
            speaker = segment.get("speaker")
            text = segment.get("text", "")
            start_time = segment.get("start_time", 0.0)
            
            # Skip segments with missing or invalid data
            if not speaker or not text:
                print(f"  ⚠️  Skipping segment {i:03d} - missing speaker or text")
                continue
            
            print(f"Processing segment {i:03d}/{len(segments)}: {speaker}")
            print(f"  Text: {text[:80]}{'...' if len(text) > 80 else ''}")
            
            try:
                # Get speaker sample path
                speaker_sample_path = self.get_speaker_sample_path(speaker)
                print(f"  Debug: Speaker sample path: {speaker_sample_path}")
                
                # Create output filename with segment number and timing
                safe_speaker = speaker.replace(' ', '_') if speaker else 'unknown_speaker'
                output_filename = f"{media_filename}_segment_{i:03d}_{safe_speaker}_t{start_time:.1f}.wav"
                output_path = os.path.join(self.output_dir, output_filename)
                print(f"  Debug: Output path: {output_path}")
                
                # Generate speech for this segment
                self.generate_speech_segment(text, speaker_sample_path, output_path, language)
                
                print(f"  ✅ Generated: {output_filename}")
                
            except Exception as e:
                print(f"  ❌ Error processing segment {i}: {e}")
                import traceback
                traceback.print_exc()
                continue
        
        print(f"\n🎉 TTS generation completed! Files saved to: {self.output_dir}")

    def create_chinese_dialogue_tts(self, json_path: str):
        """
        Create Chinese TTS audio files specifically using translated text.
        
        Args:
            json_path (str): Path to the JSON transcription file with translations
        """
        # Load transcription data
        transcription_data = self.load_transcription_data(json_path)
        
        # Robustly derive the media filename
        raw_media_path = transcription_data.get("media_file")
        print(f"Debug: raw_media_path from JSON: {raw_media_path}")
        
        if not raw_media_path:
            raw_media_path = Path(json_path).stem
            print(f"Debug: Using fallback raw_media_path: {raw_media_path}")

        try:
            if raw_media_path is None:
                print("Debug: raw_media_path is None, using 'media' as fallback")
                media_filename = "media"
            else:
                media_filename = Path(raw_media_path).stem
                print(f"Debug: media_filename derived: {media_filename}")
        except (TypeError, Exception) as e:
            print(f"Debug: Exception deriving media_filename: {e}")
            media_filename = str(raw_media_path) if raw_media_path is not None else "media"
            print(f"Debug: Using fallback media_filename: {media_filename}")
        
        if not media_filename:
            media_filename = "media"
            print(f"Debug: Empty media_filename, using 'media' as final fallback")
        
        # Get transcription segments
        segments = transcription_data.get("transcription_results", [])
        
        if not segments:
            print("Warning: No transcription segments found in JSON file")
            return
        
        # Check if we have translated text
        has_translations = any('translated_text' in segment for segment in segments)
        if not has_translations:
            print("Warning: No Chinese translations found in transcription data")
            return
        
        print(f"Generating Chinese TTS for {len(segments)} dialogue segments...")
        
        # Process each segment in order for Chinese TTS
        for i, segment in enumerate(segments, 1):
            speaker = segment.get("speaker")
            chinese_text = segment.get("translated_text", "")
            start_time = segment.get("start_time", 0.0)
            
            # Skip segments with missing or invalid data
            if not speaker or not chinese_text:
                print(f"  ⚠️  Skipping segment {i:03d} - missing speaker or Chinese text")
                continue
            
            print(f"Processing Chinese segment {i:03d}/{len(segments)}: {speaker}")
            print(f"  Chinese Text: {chinese_text[:80]}{'...' if len(chinese_text) > 80 else ''}")
            
            try:
                # Get speaker sample path
                speaker_sample_path = self.get_speaker_sample_path(speaker)
                print(f"  Debug: Speaker sample path: {speaker_sample_path}")
                
                # Create output filename with Chinese indicator
                safe_speaker = speaker.replace(' ', '_') if speaker else 'unknown_speaker'
                output_filename = f"{media_filename}_segment_{i:03d}_{safe_speaker}_chinese_t{start_time:.1f}.wav"
                output_path = os.path.join(self.output_dir, output_filename)
                print(f"  Debug: Output path: {output_path}")
                
                # Generate Chinese speech for this segment
                self.generate_speech_segment(chinese_text, speaker_sample_path, output_path, "zh-cn")
                
                print(f"  ✅ Generated Chinese: {output_filename}")
                
            except Exception as e:
                print(f"  ❌ Error processing Chinese segment {i}: {e}")
                import traceback
                traceback.print_exc()
                continue
        
        print(f"\n🎉 Chinese TTS generation completed! Files saved to: {self.output_dir}")

    def create_combined_dialogue(self, json_path: str, language: str = "en"):
        """
        Create individual TTS files for the dialogue in both languages if translations are available.
        
        Args:
            json_path (str): Path to the JSON transcription file
            language (str): Language code for the model
        """
        # Generate English TTS
        self.create_dialogue_tts(json_path, language)
        
        # Load transcription data to check for translations
        transcription_data = self.load_transcription_data(json_path)
        segments = transcription_data.get("transcription_results", [])
        
        # Check if we have Chinese translations
        has_translations = any('translated_text' in segment for segment in segments)
        if has_translations:
            print("\n🌏 Chinese translations detected - generating Chinese TTS...")
            self.create_chinese_dialogue_tts(json_path)
        
        # List all generated files for user reference
        tts_files = sorted([f for f in os.listdir(self.output_dir) if f.endswith('.wav')])
        
        if tts_files:
            print(f"\n📁 Generated TTS files ({len(tts_files)} total):")
            for file in tts_files:
                print(f"   - {file}")
        else:
            print("\n⚠️  No TTS files were generated.") 