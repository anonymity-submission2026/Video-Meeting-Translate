import os
import json
from datetime import datetime
from dotenv import load_dotenv

from services.stt_google import GoogleSpeechVideoTranscriber, GoogleTextToSpeech
from services.translation_serivce import TranslationService
from services.speaker_sample import SpeakerSample
from google.cloud import texttospeech


class MethodA:
    def __init__(self):
        # Load environment variables
        load_dotenv()

    def format_time(self, seconds):
        hours = int(seconds // 3600)
        minutes = int((seconds % 3600) // 60)
        secs = int(seconds % 60)
        return f"{hours:02d}:{minutes:02d}:{secs:02d}"

    def normalize_speaker_labels(self, transcription_results):
        if not transcription_results:
            return transcription_results
        unique_speakers = sorted(set(result['speaker'] for result in transcription_results))
        speaker_mapping = {orig: f"Speaker {i}" for i, orig in enumerate(unique_speakers, 1)}
        normalized = []
        for result in transcription_results:
            item = result.copy()
            item['speaker'] = speaker_mapping[result['speaker']]
            normalized.append(item)
        return normalized

    def run(self):
        """Run Method A: STT -> Translate -> Google TTS (two neutral voices)."""
        print("Running Method A - Google TTS (Neutral Voices)")
        print("=" * 50)

        # Validate env
        gcs_bucket_name = os.getenv('BUCKET_NAME')
        if not gcs_bucket_name:
            print("Error: BUCKET_NAME environment variable is required.")
            print("Please set BUCKET_NAME in your .env file.")
            raise SystemExit(1)

        video_input_filepath = os.getenv('VIDEO_INPUT_FILEPATH')
        if not video_input_filepath:
            print("Error: VIDEO_INPUT_FILEPATH environment variable is required.")
            print("Please set VIDEO_INPUT_FILEPATH in your .env file.")
            raise SystemExit(1)

        # XTTS-compatible segmentation (used by STT splitter as well)
        max_segment_length = int(os.getenv('MAX_SEGMENT_LENGTH', '200'))
        split_on_sentences = os.getenv('SPLIT_ON_SENTENCES', 'true').lower() == 'true'

        # Resolve media path
        media_path = video_input_filepath
        if not os.path.isfile(media_path):
            cand = os.path.join("_data/input", video_input_filepath)
            if os.path.isfile(cand):
                media_path = cand
            else:
                print(f"Error: Input file not found: {video_input_filepath}")
                raise SystemExit(1)

        # Output directories
        base_output_dir = os.path.join("_data", "output", "MethodA")
        tts_output_dir = os.path.join(base_output_dir, "tts")
        os.makedirs(base_output_dir, exist_ok=True)
        os.makedirs(tts_output_dir, exist_ok=True)

        # Initialize services
        transcriber = GoogleSpeechVideoTranscriber(
            gcs_bucket_name=gcs_bucket_name,
            min_speakers=2,
            max_speakers=2,
            max_segment_length=max_segment_length,
            split_on_sentences=split_on_sentences
        )
        translator = TranslationService()

        # Transcribe
        print(f"\nProcessing: {os.path.basename(media_path)}")
        print("Processing and transcribing... This may take a while.")
        transcription_results = transcriber.transcribe(media_path)
        normalized_results = self.normalize_speaker_labels(transcription_results)

        # Translate
        try:
            print("\n🌏 Translating transcription to Chinese...")
            translated_results = translator.translate_transcription_segments(normalized_results)
            print("✅ Translation completed successfully!")
        except Exception as e:
            print(f"⚠️  Warning: Could not translate transcription: {e}")
            translated_results = normalized_results

        # Prepare JSON data and paths
        media_filename = os.path.splitext(os.path.basename(media_path))[0]
        txt_filename = f"{media_filename}_transcription.txt"
        json_filename = f"{media_filename}_transcription.json"
        txt_path = os.path.join(base_output_dir, txt_filename)
        json_path = os.path.join(base_output_dir, json_filename)

        json_data = {
            "media_file": os.path.basename(media_path),
            "generated": datetime.now().isoformat(),
            "transcription_results": translated_results
        }

        # Create speaker samples (to be consistent with MethodC outputs)
        try:
            print("\n🎤 Creating speaker samples...")
            with open(json_path, 'w', encoding='utf-8') as f:
                json.dump(json_data, f, indent=2, ensure_ascii=False)
            SpeakerSample().create_speaker_samples(json_path, media_path)
            print("✅ Speaker samples created successfully!")
        except Exception as e:
            print(f"⚠️  Warning: Could not create speaker samples: {e}")

        # Write human-readable TXT with summary and details
        with open(txt_path, 'w', encoding='utf-8') as f:
            f.write("=" * 80 + "\n")
            f.write("TRANSCRIPTION REPORT\n")
            f.write(f"Media File: {os.path.basename(media_path)}\n")
            f.write(f"Generated: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}\n")
            f.write("=" * 80 + "\n\n")

            total_segments = len(translated_results)
            if total_segments > 0:
                speakers = set(r['speaker'] for r in translated_results)
                total_duration = max(r['end_time'] for r in translated_results)
                avg_confidence = sum(r['confidence'] for r in translated_results) / total_segments

                f.write("SUMMARY:\n")
                f.write(f"  Total Segments: {total_segments}\n")
                f.write(f"  Speakers Detected: {len(speakers)} ({', '.join(sorted(speakers))})\n")
                f.write(f"  Total Duration: {self.format_time(total_duration)}\n")
                f.write(f"  Average Confidence: {avg_confidence:.2%}\n")
                f.write("\n" + "-" * 80 + "\n\n")

            f.write("DETAILED TRANSCRIPTION:\n\n")
            for i, result in enumerate(translated_results, 1):
                speaker = result['speaker']
                f.write(f"[{i:03d}] {speaker}\n")
                f.write(f"      Time: {self.format_time(result['start_time'])} - {self.format_time(result['end_time'])}\n")
                f.write(f"      Confidence: {result['confidence']:.2%}\n")
                f.write(f"      Words: {result['word_count']}\n")
                original_text = result.get('original_text', result.get('text', ''))
                translated_text = result.get('translated_text', result.get('text', ''))
                if 'original_text' in result and 'translated_text' in result:
                    f.write(f"      Original Text: {original_text}\n")
                    f.write(f"      Chinese Translation: {translated_text}\n")
                else:
                    f.write(f"      Text: {result.get('text', '')}\n")
                f.write("\n")

            f.write("\n" + "=" * 80 + "\n")
            f.write("CHRONOLOGICAL TRANSCRIPT:\n")
            f.write("=" * 80 + "\n\n")
            for result in translated_results:
                speaker = result['speaker']
                original_text = result.get('original_text', result.get('text', ''))
                translated_text = result.get('translated_text', result.get('text', ''))
                if 'original_text' in result and 'translated_text' in result:
                    f.write(f"[{self.format_time(result['start_time'])}] {speaker}:\n")
                    f.write(f"  EN: {original_text}\n")
                    f.write(f"  中文: {translated_text}\n\n")
                else:
                    f.write(f"[{self.format_time(result['start_time'])}] {speaker}: {result.get('text', '')}\n")

        # Persist JSON (possibly updated or created above)
        with open(json_path, 'w', encoding='utf-8') as f:
            json.dump(json_data, f, indent=2, ensure_ascii=False)

        # Create separate Chinese translation files if available
        if translated_results and ('original_text' in translated_results[0]):
            try:
                print("\n📄 Creating separate Chinese translation files...")
                translator.create_translated_output_files(json_data, base_output_dir, media_filename)
                print("✅ Chinese translation files created successfully!")
            except Exception as e:
                print(f"⚠️  Warning: Could not create Chinese translation files: {e}")

        # Google TTS generation with two neutral voices (alternate by speaker)
        try:
            print("\n🔊 Generating TTS with Google Text-to-Speech (neutral voices)...")
            tts = GoogleTextToSpeech(output_dir=tts_output_dir)

            # Build mapping Speaker -> voice name (neutral). Ensure two distinct voices.
            speakers = sorted(set(r['speaker'] for r in translated_results))
            en_voice_names = tts.pick_voices(desired_gender=texttospeech.SsmlVoiceGender.NEUTRAL, count=2, language_code="en-US")
            zh_voice_names = tts.pick_voices(desired_gender=texttospeech.SsmlVoiceGender.NEUTRAL, count=2, language_code="cmn-CN")
            # Fallback if API returns fewer than 2
            if len(en_voice_names) == 0:
                en_voice_names = [None, None]
            elif len(en_voice_names) == 1:
                en_voice_names = [en_voice_names[0], en_voice_names[0]]
            if len(zh_voice_names) == 0:
                zh_voice_names = [None, None]
            elif len(zh_voice_names) == 1:
                zh_voice_names = [zh_voice_names[0], zh_voice_names[0]]

            speaker_to_voice_en = {}
            speaker_to_voice_zh = {}
            for idx, spk in enumerate(speakers):
                voice_idx = idx % 2
                speaker_to_voice_en[spk] = en_voice_names[voice_idx]
                speaker_to_voice_zh[spk] = zh_voice_names[voice_idx]

            # Generate EN
            tts.create_dialogue_tts(json_path, speaker_to_voice_en=speaker_to_voice_en, language_code="en-US", default_gender=texttospeech.SsmlVoiceGender.NEUTRAL)
            # Generate ZH if available
            tts.create_chinese_dialogue_tts(json_path, speaker_to_voice_zh=speaker_to_voice_zh, language_code="cmn-CN", default_gender=texttospeech.SsmlVoiceGender.NEUTRAL)
            print("✅ TTS generation completed successfully!")
        except Exception as e:
            print(f"⚠️  Warning: Could not generate TTS: {e}")

        print(f"\n✅ Method A completed!")
        print(f"   Text output: {txt_path}")
        print(f"   JSON output: {json_path}")
        if translated_results:
            speakers = set(r['speaker'] for r in translated_results)
            avg_confidence = sum(r['confidence'] for r in translated_results) / len(translated_results)
            print(f"   Speakers detected: {len(speakers)}")
            print(f"   Average confidence: {avg_confidence:.2%}")
