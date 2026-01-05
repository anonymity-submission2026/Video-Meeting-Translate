import os
import glob
import json
from datetime import datetime
from dotenv import load_dotenv
from services.stt_google import GoogleSpeechVideoTranscriber
from services.speaker_sample import SpeakerSample
from services.stt_XTTSv2 import XTTSv2TextToSpeech
from services.translation_serivce import TranslationService
from services.gender_detection_service import GenderDetectionService

class MethodC:
    def __init__(self):
        # Load environment variables
        load_dotenv()
    
    def format_time(self, seconds):
        """Convert seconds to HH:MM:SS format."""
        hours = int(seconds // 3600)
        minutes = int((seconds % 3600) // 60)
        secs = int(seconds % 60)
        return f"{hours:02d}:{minutes:02d}:{secs:02d}"

    def normalize_speaker_labels(self, transcription_results):
        """Normalize speaker labels to sequential numbers (Speaker 1, Speaker 2, etc.)"""
        if not transcription_results:
            return transcription_results
        
        # Find all unique speakers and sort them for consistent ordering
        unique_speakers = sorted(set(result['speaker'] for result in transcription_results))
        
        # Create mapping from original speakers to normalized speakers
        speaker_mapping = {}
        for i, original_speaker in enumerate(unique_speakers, 1):
            speaker_mapping[original_speaker] = f"Speaker {i}"
        
        # Apply the mapping to all transcription results
        normalized_results = []
        for result in transcription_results:
            normalized_result = result.copy()
            normalized_result['speaker'] = speaker_mapping[result['speaker']]
            normalized_results.append(normalized_result)
        
        return normalized_results

    def process_video_files(self, video_input_filepath: str):
        """Process a single media file specified by path."""
        
        # Get GCS bucket name from environment variable
        gcs_bucket_name = os.getenv('BUCKET_NAME')
        if not gcs_bucket_name:
            print("Error: BUCKET_NAME environment variable is required.")
            print("Please set BUCKET_NAME in your .env file.")
            return

        # Set speaker detection to exactly 2 speakers
        min_speakers, max_speakers = 2, 2
        print(f"Using speaker detection for exactly {min_speakers} speakers")

        # XTTS-v2 compatibility settings
        max_segment_length = int(os.getenv('MAX_SEGMENT_LENGTH', '200'))  # characters
        split_on_sentences = os.getenv('SPLIT_ON_SENTENCES', 'true').lower() == 'true'
        
        print(f"XTTS-v2 Segmentation: max_length={max_segment_length}, split_sentences={split_on_sentences}")

        # Initialize the transcriber with XTTS-v2 compatibility
        try:
            transcriber = GoogleSpeechVideoTranscriber(
                gcs_bucket_name=gcs_bucket_name,
                min_speakers=min_speakers,
                max_speakers=max_speakers,
                max_segment_length=max_segment_length,
                split_on_sentences=split_on_sentences
            )
        except (ValueError, FileNotFoundError) as e:
            print(f"Error initializing transcriber: {e}")
            print("Please ensure your .env file is configured correctly and you have authenticated with Google Cloud.")
            return

        # Resolve the input path
        media_path = video_input_filepath
        if not os.path.isfile(media_path):
            candidate = os.path.join("_data/input", video_input_filepath)
            if os.path.isfile(candidate):
                media_path = candidate
            else:
                print(f"Error: Input file not found: {video_input_filepath}")
                return

        # Define output directory under MethodC
        output_dir = os.path.join("_data", "output", "MethodC")
        os.makedirs(output_dir, exist_ok=True)

        try:
            print(f"\nProcessing: {os.path.basename(media_path)}")
            print("Processing and transcribing... This may take a while.")

            # Transcribe the media file
            transcription_results = transcriber.transcribe(media_path)

            # Normalize speaker labels for consistent numbering
            normalized_transcription_results = self.normalize_speaker_labels(transcription_results)

            # Translate the transcription to Chinese
            try:
                print("\n🌏 Translating transcription to Chinese...")
                translation_service = TranslationService()
                translated_transcription_results = translation_service.translate_transcription_segments(normalized_transcription_results)
                print("✅ Translation completed successfully!")
            except Exception as e:
                print(f"⚠️  Warning: Could not translate transcription: {e}")
                # Continue with original transcription if translation fails
                translated_transcription_results = normalized_transcription_results

            # Save transcription data as JSON (will be updated with gender info later)
            json_data = {
                "media_file": os.path.basename(media_path),
                "generated": datetime.now().isoformat(),
                "transcription_results": translated_transcription_results
            }

            # Create output filenames
            media_filename = os.path.splitext(os.path.basename(media_path))[0]
            output_filename = f"{media_filename}_transcription.txt"
            output_path = os.path.join(output_dir, output_filename)

            # Also create JSON output
            json_filename = f"{media_filename}_transcription.json"
            json_output_path = os.path.join(output_dir, json_filename)

            # Create speaker samples first (needed for gender detection)
            try:
                print("\n🎤 Creating speaker samples...")
                # Save samples under MethodC/samples
                samples_output_dir = os.path.join(output_dir, "samples")
                speaker_sampler = SpeakerSample(samples_output_dir=samples_output_dir)
                # Write temporary JSON for speaker sample creation
                with open(json_output_path, 'w', encoding='utf-8') as f:
                    json.dump(json_data, f, indent=2, ensure_ascii=False)
                speaker_sampler.create_speaker_samples(json_output_path, media_path)
                print("✅ Speaker samples created successfully!")
            except Exception as e:
                print(f"⚠️  Warning: Could not create speaker samples: {e}")

            # Perform gender detection BEFORE writing files
            gender_results = {}
            try:
                print("\n🔍 Performing gender detection...")
                # Detect gender from samples saved in MethodC/samples
                gender_detector = GenderDetectionService(samples_dir=samples_output_dir)
                gender_results = gender_detector.analyze_all_speakers(json_data)
                print("✅ Gender detection completed successfully!")
                
                # Add gender metadata to JSON data
                if gender_results:
                    json_data["speaker_metadata"] = {}
                    for speaker, gender_info in gender_results.items():
                        json_data["speaker_metadata"][speaker] = {
                            "gender": gender_info.get("gender", "unknown"),
                            "gender_confidence": gender_info.get("confidence", 0.0),
                            "gender_reasoning": gender_info.get("reasoning", ""),
                            "f0_mean": gender_info.get("f0_mean", 0.0),
                            "spectral_centroid": gender_info.get("spectral_centroid", 0.0)
                        }
                
            except Exception as e:
                print(f"⚠️  Warning: Could not perform gender detection: {e}")
                gender_results = {}  # Ensure it's always initialized

            # Write transcription to file
            with open(output_path, 'w', encoding='utf-8') as f:
                # Write header
                f.write("=" * 80 + "\n")
                f.write(f"TRANSCRIPTION REPORT\n")
                f.write(f"Media File: {os.path.basename(media_path)}\n")
                f.write(f"Generated: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}\n")
                f.write("=" * 80 + "\n\n")

                # Write summary
                total_segments = len(translated_transcription_results)
                if total_segments > 0:
                    speakers = set(result['speaker'] for result in translated_transcription_results)
                    total_duration = max(result['end_time'] for result in translated_transcription_results)
                    avg_confidence = sum(result['confidence'] for result in translated_transcription_results) / total_segments

                    f.write("SUMMARY:\n")
                    f.write(f"  Total Segments: {total_segments}\n")
                    f.write(f"  Speakers Detected: {len(speakers)} ({', '.join(sorted(speakers))})\n")
                    f.write(f"  Total Duration: {self.format_time(total_duration)}\n")
                    f.write(f"  Average Confidence: {avg_confidence:.2%}\n")
                    
                    # Add speaker gender information if available
                    if gender_results:
                        f.write(f"  Speaker Gender Analysis:\n")
                        for speaker in sorted(speakers):
                            gender_info = gender_results.get(speaker, {})
                            gender = gender_info.get('gender', 'unknown')
                            confidence = gender_info.get('confidence', 0.0)
                            if gender != 'unknown':
                                f.write(f"    {speaker}: {gender} ({confidence:.1%} confidence)\n")
                            else:
                                f.write(f"    {speaker}: {gender}\n")
                    
                    f.write("\n" + "-" * 80 + "\n\n")

                # Write detailed transcription
                f.write("DETAILED TRANSCRIPTION:\n\n")

                for i, result in enumerate(translated_transcription_results, 1):
                    speaker = result['speaker']
                    # Get gender information for this speaker
                    gender_info = gender_results.get(speaker, {}) if gender_results else {}
                    gender = gender_info.get('gender', 'unknown')
                    gender_suffix = f" ({gender})" if gender != 'unknown' else ""
                    
                    f.write(f"[{i:03d}] {speaker}{gender_suffix}\n")
                    f.write(f"      Time: {self.format_time(result['start_time'])} - {self.format_time(result['end_time'])}\n")
                    f.write(f"      Confidence: {result['confidence']:.2%}\n")
                    f.write(f"      Words: {result['word_count']}\n")
                    # Show both original and translated text if available
                    original_text = result.get('original_text', result.get('text', ''))
                    translated_text = result.get('translated_text', result.get('text', ''))
                    if 'original_text' in result and 'translated_text' in result:
                        f.write(f"      Original Text: {original_text}\n")
                        f.write(f"      Chinese Translation: {translated_text}\n")
                    else:
                        f.write(f"      Text: {result.get('text', '')}\n")
                    f.write("\n")

                # Write chronological transcript
                f.write("\n" + "=" * 80 + "\n")
                f.write("CHRONOLOGICAL TRANSCRIPT:\n")
                f.write("=" * 80 + "\n\n")

                for result in translated_transcription_results:
                    speaker = result['speaker']
                    # Get gender information for this speaker
                    gender_info = gender_results.get(speaker, {}) if gender_results else {}
                    gender = gender_info.get('gender', 'unknown')
                    gender_suffix = f" ({gender})" if gender != 'unknown' else ""
                    
                    original_text = result.get('original_text', result.get('text', ''))
                    translated_text = result.get('translated_text', result.get('text', ''))
                    if 'original_text' in result and 'translated_text' in result:
                        f.write(f"[{self.format_time(result['start_time'])}] {speaker}{gender_suffix}:\n")
                        f.write(f"  EN: {original_text}\n")
                        f.write(f"  中文: {translated_text}\n\n")
                    else:
                        f.write(f"[{self.format_time(result['start_time'])}] {speaker}{gender_suffix}: {result.get('text', '')}\n")

            with open(json_output_path, 'w', encoding='utf-8') as f:
                json.dump(json_data, f, indent=2, ensure_ascii=False)

            # Create separate Chinese translation files if translation was successful
            if 'original_text' in translated_transcription_results[0] if translated_transcription_results else False:
                try:
                    print("\n📄 Creating separate Chinese translation files...")
                    translation_service.create_translated_output_files(json_data, output_dir, media_filename)
                    print("✅ Chinese translation files created successfully!")
                except Exception as e:
                    print(f"⚠️  Warning: Could not create Chinese translation files: {e}")

            # Generate TTS using XTTS-v2
            try:
                print("\n🔊 Generating TTS with XTTS-v2...")
                # Generate TTS under MethodC/tts
                tts_output_dir = os.path.join(output_dir, "tts")
                tts_generator = XTTSv2TextToSpeech(output_dir=tts_output_dir)
                tts_generator.create_combined_dialogue(json_output_path)
                print("✅ TTS generation completed successfully!")
            except Exception as e:
                print(f"⚠️  Warning: Could not generate TTS: {e}")

            print(f"\n✅ Transcription completed!")
            print(f"   Text output saved to: {output_path}")
            print(f"   JSON output saved to: {json_output_path}")
            print(f"   Segments processed: {len(translated_transcription_results)}")

            if translated_transcription_results:
                speakers = set(result['speaker'] for result in translated_transcription_results)
                avg_confidence = sum(result['confidence'] for result in translated_transcription_results) / len(translated_transcription_results)
                print(f"   Speakers detected: {len(speakers)}")
                print(f"   Average confidence: {avg_confidence:.2%}")
                
                # Check if translation was performed
                has_translation = any('original_text' in result for result in translated_transcription_results)
                if has_translation:
                    print(f"   🌏 Chinese translation included in output files")
                    chinese_txt_file = f"{media_filename}_transcription_chinese.txt"
                    chinese_json_file = f"{media_filename}_transcription_chinese.json"
                    print(f"   📄 Separate Chinese files: {chinese_txt_file}, {chinese_json_file}")
                
                # Show gender detection results
                if gender_results:
                    print(f"   🔍 Gender analysis completed for {len(gender_results)} speakers:")
                    for speaker, gender_info in gender_results.items():
                        gender = gender_info.get('gender', 'unknown')
                        confidence = gender_info.get('confidence', 0.0)
                        if gender != 'unknown':
                            print(f"      {speaker}: {gender} ({confidence:.1%} confidence)")
                        else:
                            print(f"      {speaker}: {gender}")

        except Exception as e:
            print(f"❌ Error processing {os.path.basename(media_path)}: {str(e)}")
            return

    def run(self):
        """Main entry point for Method C."""
        print("Running Method C - Video Transcription Tool")
        print("=" * 50)

        try:
            video_input_filepath = os.getenv('VIDEO_INPUT_FILEPATH')
            if not video_input_filepath:
                print("Error: VIDEO_INPUT_FILEPATH environment variable is required.")
                print("Please set VIDEO_INPUT_FILEPATH in your .env file.")
                raise SystemExit(1)

            self.process_video_files(video_input_filepath)
            print("\n🎉 All processing completed!")
        except KeyboardInterrupt:
            print("\n⚠️  Process interrupted by user.")
        except SystemExit:
            pass
        except Exception as e:
            print(f"\n❌ Fatal error: {str(e)}")
