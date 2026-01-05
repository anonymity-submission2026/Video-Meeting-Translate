import os
import tempfile
import subprocess
import re
from pathlib import Path
from typing import List, Dict, Any
from dotenv import load_dotenv
from google.cloud import speech
from google.cloud import texttospeech
from google.cloud import storage
import time

# Load environment variables
load_dotenv()


class GoogleSpeechVideoTranscriber:
    """
    A class to transcribe video files using Google Cloud Speech-to-Text API.
    Extracts audio from video using FFMPEG and performs speaker diarization.
    Enhanced with intelligent segmentation for XTTS-v2 compatibility.
    """

    def __init__(self, gcs_bucket_name: str, min_speakers: int = 1, max_speakers: int = 6, 
                 max_segment_length: int = 200, split_on_sentences: bool = True):
        """Initialize the transcriber with Google Cloud credentials and GCS bucket."""
        # Set up Google Cloud credentials from service account file
        credentials_path = os.getenv('GOOGLE_CLOUD_API_KEY')
        if not credentials_path or not os.path.exists(credentials_path):
            raise ValueError(
                "GOOGLE_CLOUD_API_KEY not found or path is invalid. "
                "Please set it to the path of your Google Cloud service account JSON file."
            )
        os.environ['GOOGLE_APPLICATION_CREDENTIALS'] = credentials_path

        self.speech_client = speech.SpeechClient()
        self.storage_client = storage.Client()
        self.gcs_bucket_name = gcs_bucket_name
        
        # Segmentation parameters for XTTS-v2 compatibility
        self.max_segment_length = max_segment_length  # Maximum characters per segment
        self.split_on_sentences = split_on_sentences   # Whether to split on sentence boundaries

        self.diarization_config = speech.SpeakerDiarizationConfig(
            enable_speaker_diarization=True,
            min_speaker_count=min_speakers,
            max_speaker_count=max_speakers,
        )
        self.recognition_config = speech.RecognitionConfig(
            encoding=speech.RecognitionConfig.AudioEncoding.LINEAR16,
            sample_rate_hertz=16000,
            language_code="en-US",
            model="video",
            use_enhanced=True,
            diarization_config=self.diarization_config,
            enable_automatic_punctuation=True,
            enable_word_time_offsets=True,
            enable_word_confidence=True,
        )

    def _upload_to_gcs(self, file_path: str) -> str:
        """Uploads a file to Google Cloud Storage and returns the GCS URI."""
        bucket = self.storage_client.bucket(self.gcs_bucket_name)
        blob_name = Path(file_path).name
        blob = bucket.blob(blob_name)

        print(f"Uploading {blob_name} to GCS bucket {self.gcs_bucket_name}...")
        blob.upload_from_filename(file_path)
        print("Upload complete.")

        return f"gs://{self.gcs_bucket_name}/{blob_name}"

    def _delete_from_gcs(self, gcs_uri: str):
        """Deletes a file from Google Cloud Storage."""
        bucket_name = gcs_uri.split('/')[2]
        blob_name = '/'.join(gcs_uri.split('/')[3:])
        bucket = self.storage_client.bucket(bucket_name)
        blob = bucket.blob(blob_name)
        
        if blob.exists():
            print(f"Deleting {blob_name} from GCS bucket {bucket_name}...")
            blob.delete()
            print("Deletion complete.")

    def extract_audio_from_video(self, video_path: str) -> str:
        """
        Extract audio from video file using FFMPEG.
        
        Args:
            video_path (str): Path to the input video file
            
        Returns:
            str: Path to the extracted audio file
        """
        # Create temporary file for extracted audio
        temp_audio = tempfile.NamedTemporaryFile(suffix='.wav', delete=False)
        temp_audio_path = temp_audio.name
        temp_audio.close()
        
        try:
            # FFMPEG command to extract audio
            cmd = [
                'ffmpeg',
                '-i', video_path,
                '-acodec', 'pcm_s16le',  # 16-bit linear PCM
                '-ar', '16000',          # 16kHz sample rate
                '-ac', '1',              # Mono channel
                '-y',                    # Overwrite output file
                temp_audio_path
            ]
            
            # Run FFMPEG command
            subprocess.run(
                cmd,
                capture_output=True,
                text=True,
                check=True
            )
            
            return temp_audio_path
            
        except subprocess.CalledProcessError as e:
            # Clean up temporary file on error
            if os.path.exists(temp_audio_path):
                os.unlink(temp_audio_path)
            raise RuntimeError(f"FFMPEG error: {e.stderr}")
        except FileNotFoundError:
            # Clean up temporary file on error
            if os.path.exists(temp_audio_path):
                os.unlink(temp_audio_path)
            raise RuntimeError("FFMPEG not found. Please install FFMPEG and add it to your PATH.")

    def transcribe_audio_with_diarization(self, audio_path: str) -> List[Dict[str, Any]]:
        """
        Transcribe audio file using Google Speech-to-Text with speaker diarization.
        
        Args:
            audio_path (str): Path to the audio file
            
        Returns:
            List[Dict[str, Any]]: List of transcription segments with speaker info
        """
        gcs_uri = None
        try:
            # Upload to GCS
            gcs_uri = self._upload_to_gcs(audio_path)
            
            # Transcribe from GCS URI
            audio = speech.RecognitionAudio(uri=gcs_uri)
            operation = self.speech_client.long_running_recognize(
                config=self.recognition_config, audio=audio
            )

            print("Waiting for transcription to complete... This may take a while.")
            response = operation.result(timeout=900)  # 15-minute timeout
            print("Transcription complete.")
            
            return self._process_diarization_response(response)
        
        finally:
            # Clean up GCS file
            if gcs_uri:
                self._delete_from_gcs(gcs_uri)

    def _process_diarization_response(self, response) -> List[Dict[str, Any]]:
        """Processes the diarized response from the API in a stable way."""
        transcription_results = []

        # Always pick the last available result that has word timings (stable choice)
        results = getattr(response, "results", [])
        num_results = len(results)
        selected_index = None
        for idx in range(num_results - 1, -1, -1):
            result = results[idx]
            if result.alternatives and result.alternatives[0].words:
                selected_index = idx
                break

        if selected_index is None:
            return []

        alternative = results[selected_index].alternatives[0]
        words_info = alternative.words or []

        diarized_words_count = sum(
            1 for w in words_info if hasattr(w, "speaker_tag") and w.speaker_tag is not None
        )
        print(
            f"Debug: results={num_results}, selected_result_index={selected_index}, "
            f"words={len(words_info)}, diarized_words={diarized_words_count}"
        )

        # Group words by speaker tag
        current_speaker_tag = None
        current_segment = None

        for word_info in words_info:
            # Only process words that have speaker tags (diarized words)
            if not hasattr(word_info, 'speaker_tag') or word_info.speaker_tag is None:
                continue

            if current_speaker_tag != word_info.speaker_tag:
                if current_segment:
                    # Process and potentially split the segment before adding
                    processed_segments = self._process_segment_for_xtts(current_segment)
                    transcription_results.extend(processed_segments)

                current_speaker_tag = word_info.speaker_tag
                current_segment = {
                    'speaker': f"Speaker {current_speaker_tag}",
                    'start_time': word_info.start_time.total_seconds(),
                    'words': [],
                }

            current_segment['words'].append(word_info)

        # Add the last segment
        if current_segment:
            processed_segments = self._process_segment_for_xtts(current_segment)
            transcription_results.extend(processed_segments)

        print(f"Debug: initial_segments={len(transcription_results)}")

        # Merge adjacent segments for the same speaker to improve stability
        merged_segments = self._merge_adjacent_segments(transcription_results, max_gap_seconds=0.6)
        print(f"Debug: merged_segments={len(merged_segments)}")
        return merged_segments

    def _merge_adjacent_segments(self, segments: List[Dict[str, Any]], max_gap_seconds: float = 0.5) -> List[Dict[str, Any]]:
        """Merge consecutive segments from the same speaker when separated by a small gap."""
        if not segments:
            return segments

        merged: List[Dict[str, Any]] = []
        for seg in segments:
            if merged:
                prev = merged[-1]
                gap = seg.get('start_time', 0.0) - prev.get('end_time', 0.0)
                if seg.get('speaker') == prev.get('speaker') and gap <= max_gap_seconds:
                    prev_words = (prev.get('word_count', 0) or 0)
                    seg_words = (seg.get('word_count', 0) or 0)
                    total_words = prev_words + seg_words

                    # Merge fields
                    prev['text'] = (prev.get('text', '') + ' ' + seg.get('text', '')).strip()
                    prev['end_time'] = seg.get('end_time', prev.get('end_time'))
                    prev['word_count'] = total_words

                    if total_words > 0:
                        prev_conf = prev.get('confidence', 0.0)
                        seg_conf = seg.get('confidence', 0.0)
                        prev['confidence'] = ((prev_conf * prev_words) + (seg_conf * seg_words)) / total_words
                    else:
                        # Fallback to simple average
                        prev['confidence'] = (prev.get('confidence', 0.0) + seg.get('confidence', 0.0)) / 2.0

                    continue

            merged.append({
                'speaker': seg.get('speaker'),
                'start_time': seg.get('start_time'),
                'end_time': seg.get('end_time'),
                'confidence': seg.get('confidence', 0.0),
                'text': seg.get('text', ''),
                'word_count': seg.get('word_count', 0),
            })

        return merged

    def _process_segment_for_xtts(self, segment: Dict[str, Any]) -> List[Dict[str, Any]]:
        """
        Process a segment and split it into XTTS-v2 compatible chunks if needed.
        
        Args:
            segment: Raw segment with words and speaker info
            
        Returns:
            List of processed segments, potentially split for XTTS-v2 compatibility
        """
        words = segment['words']
        full_text = ' '.join(word.word for word in words)
        
        # If the segment is short enough, return as-is
        if len(full_text) <= self.max_segment_length:
            return [self._finalize_segment(segment)]
        
        # Split the segment intelligently
        if self.split_on_sentences:
            return self._split_segment_by_sentences(segment)
        else:
            return self._split_segment_by_length(segment)

    def _split_segment_by_sentences(self, segment: Dict[str, Any]) -> List[Dict[str, Any]]:
        """
        Split a segment by sentence boundaries while preserving speaker identity.
        """
        words = segment['words']
        speaker = segment['speaker']
        
        # Group words into sentences based on punctuation
        sentence_groups = []
        current_sentence = []
        
        for word in words:
            current_sentence.append(word)
            
            # Check if this word ends a sentence
            if self._is_sentence_end(word.word):
                sentence_groups.append(current_sentence)
                current_sentence = []
        
        # Add any remaining words as the last sentence
        if current_sentence:
            sentence_groups.append(current_sentence)
        
        # Create segments from sentence groups, combining short sentences
        segments = []
        current_segment_words = []
        
        for sentence_words in sentence_groups:
            # Check if adding this sentence would exceed the limit
            potential_text = ' '.join(word.word for word in current_segment_words + sentence_words)
            
            if len(potential_text) > self.max_segment_length and current_segment_words:
                # Finalize current segment
                segments.append(self._create_segment_from_words(current_segment_words, speaker))
                current_segment_words = sentence_words
            else:
                # Add to current segment
                current_segment_words.extend(sentence_words)
        
        # Add the final segment
        if current_segment_words:
            segments.append(self._create_segment_from_words(current_segment_words, speaker))
        
        return segments

    def _split_segment_by_length(self, segment: Dict[str, Any]) -> List[Dict[str, Any]]:
        """
        Split a segment by length, trying to break at word boundaries.
        """
        words = segment['words']
        speaker = segment['speaker']
        segments = []
        
        current_words = []
        current_length = 0
        
        for word in words:
            word_text = word.word
            
            # Check if adding this word would exceed the limit
            if current_length + len(word_text) + 1 > self.max_segment_length and current_words:
                # Finalize current segment
                segments.append(self._create_segment_from_words(current_words, speaker))
                current_words = [word]
                current_length = len(word_text)
            else:
                # Add to current segment
                current_words.append(word)
                current_length += len(word_text) + (1 if current_words else 0)  # +1 for space
        
        # Add the final segment
        if current_words:
            segments.append(self._create_segment_from_words(current_words, speaker))
        
        return segments

    def _is_sentence_end(self, word: str) -> bool:
        """
        Check if a word ends a sentence based on punctuation.
        """
        # Remove common non-sentence ending punctuation
        word_clean = word.rstrip('",')
        return bool(re.search(r'[.!?]$', word_clean))

    def _create_segment_from_words(self, words: List[Any], speaker: str) -> Dict[str, Any]:
        """
        Create a segment dictionary from a list of words.
        """
        if not words:
            return None
        
        text = ' '.join(word.word for word in words)
        confidences = [word.confidence for word in words]
        avg_confidence = sum(confidences) / len(confidences) if confidences else 0.0
        
        return {
            'speaker': speaker,
            'start_time': words[0].start_time.total_seconds(),
            'end_time': words[-1].end_time.total_seconds(),
            'confidence': avg_confidence,
            'text': text,
            'word_count': len(words)
        }

    def _finalize_segment(self, segment: Dict[str, Any]) -> Dict[str, Any]:
        """Converts a segment into the final format expected by main.py."""
        words = segment['words']
        text = ' '.join(word.word for word in words)
        
        confidences = [word.confidence for word in words]
        avg_confidence = sum(confidences) / len(confidences) if confidences else 0.0
        
        return {
            'speaker': segment['speaker'],
            'start_time': segment['start_time'],
            'end_time': words[-1].end_time.total_seconds(),
            'confidence': avg_confidence,
            'text': text,
            'word_count': len(words)
        }

    def transcribe(self, video_path: str) -> List[Dict[str, Any]]:
        """
        Main method to transcribe a video file.
        
        Args:
            video_path (str): Path to the input video file
            
        Returns:
            List[Dict[str, Any]]: List of transcription segments with speaker diarization
        """
        audio_path = None
        
        try:
            # Step 1: Extract audio from video
            print("Extracting audio from video...")
            audio_path = self.extract_audio_from_video(video_path)
            
            # Step 2: Transcribe audio with speaker diarization
            print("Transcribing audio with speaker diarization...")
            results = self.transcribe_audio_with_diarization(audio_path)
            
            return results
            
        finally:
            # Clean up temporary audio file
            if audio_path and os.path.exists(audio_path):
                os.unlink(audio_path)


class GoogleTextToSpeech:
    """
    A class to generate speech using Google Cloud Text-to-Speech.
    Generates dialogue audio files from transcription JSON (both EN and Chinese when available).
    """

    def __init__(self, output_dir: str = "_data/output/tts"):
        # Set up Google Cloud credentials from service account file
        credentials_path = os.getenv('GOOGLE_CLOUD_API_KEY')
        if not credentials_path or not os.path.exists(credentials_path):
            raise ValueError(
                "GOOGLE_CLOUD_API_KEY not found or path is invalid. "
                "Please set it to the path of your Google Cloud service account JSON file."
            )
        os.environ['GOOGLE_APPLICATION_CREDENTIALS'] = credentials_path

        self.client = texttospeech.TextToSpeechClient()
        self.output_dir = output_dir
        os.makedirs(self.output_dir, exist_ok=True)

    def list_voices(self, language_code: str | None = None) -> List[texttospeech.Voice]:
        request = texttospeech.ListVoicesRequest(language_code=language_code) if language_code else texttospeech.ListVoicesRequest()
        response = self.client.list_voices(request=request)
        return list(response.voices)

    def pick_voices(self,
                    desired_gender: texttospeech.SsmlVoiceGender,
                    count: int = 2,
                    language_code: str = "en-US") -> List[str]:
        voices = self.list_voices(language_code)
        # Filter by desired gender first
        filtered = [v for v in voices if v.ssml_gender == desired_gender and language_code in v.language_codes]
        # Fallback: if not enough, take any in language
        if len(filtered) < count:
            filtered = [v for v in voices if language_code in v.language_codes]
        # Extract names and deduplicate while preserving order
        names = []
        seen = set()
        for v in filtered:
            for name in v.name.split(',') if v.name else []:
                n = name.strip()
                if n and n not in seen:
                    names.append(n)
                    seen.add(n)
                    if len(names) >= count:
                        break
            if len(names) >= count:
                break
        return names

    def _synthesize_segment(self,
                             text: str,
                             output_path: str,
                             language_code: str = "en-US",
                             voice_name: str = None,
                             ssml_gender: texttospeech.SsmlVoiceGender | None = None,
                             speaking_rate: float = 1.0,
                             pitch: float = 0.0) -> None:
        """Synthesize a single text segment to an audio file."""
        if not text or not text.strip():
            return

        synthesis_input = texttospeech.SynthesisInput(text=text)

        # Prefer explicit voice name when provided; otherwise pick by language+gender
        if voice_name:
            voice_params = texttospeech.VoiceSelectionParams(
                language_code=language_code,
                name=voice_name,
            )
        else:
            voice_params = texttospeech.VoiceSelectionParams(
                language_code=language_code,
                ssml_gender=ssml_gender or texttospeech.SsmlVoiceGender.NEUTRAL,
            )

        # Use LINEAR16 so we can write .wav files directly
        audio_config = texttospeech.AudioConfig(
            audio_encoding=texttospeech.AudioEncoding.LINEAR16,
            speaking_rate=speaking_rate,
            pitch=pitch,
            sample_rate_hertz=24000,
        )

        try:
            response = self.client.synthesize_speech(
                input=synthesis_input,
                voice=voice_params,
                audio_config=audio_config,
            )
        except Exception:
            # Fallback: remove voice name and try by gender only
            fallback_voice = texttospeech.VoiceSelectionParams(
                language_code=language_code,
                ssml_gender=ssml_gender or texttospeech.SsmlVoiceGender.NEUTRAL,
            )
            response = self.client.synthesize_speech(
                input=synthesis_input,
                voice=fallback_voice,
                audio_config=audio_config,
            )

        # Ensure directory exists and write file
        os.makedirs(os.path.dirname(output_path), exist_ok=True)
        with open(output_path, 'wb') as out_f:
            out_f.write(response.audio_content)

    def _load_transcription(self, json_path: str) -> Dict[str, Any]:
        import json
        with open(json_path, 'r', encoding='utf-8') as f:
            return json.load(f)

    def _derive_media_filename(self, json_data: Dict[str, Any], json_path: str) -> str:
        from pathlib import Path
        raw_media_path = json_data.get("media_file")
        try:
            if not raw_media_path:
                media_filename = Path(json_path).stem
            else:
                media_filename = Path(raw_media_path).stem
        except Exception:
            media_filename = str(raw_media_path) if raw_media_path else "media"
        return media_filename or "media"

    def create_dialogue_tts(self,
                            json_path: str,
                            speaker_to_voice_en: Dict[str, str] | None = None,
                            language_code: str = "en-US",
                            default_gender: texttospeech.SsmlVoiceGender = texttospeech.SsmlVoiceGender.NEUTRAL):
        """Create English TTS for each segment using the provided speaker->voice mapping."""
        data = self._load_transcription(json_path)
        media_filename = self._derive_media_filename(data, json_path)
        segments = data.get("transcription_results", [])
        if not segments:
            return

        for i, segment in enumerate(segments, 1):
            speaker = segment.get("speaker")
            text = segment.get("text", "").strip()
            if not speaker or not text:
                continue

            start_time = segment.get("start_time", 0.0)
            safe_speaker = speaker.replace(' ', '_') if speaker else 'unknown_speaker'
            output_filename = f"{media_filename}_segment_{i:03d}_{safe_speaker}_t{start_time:.1f}.wav"
            output_path = os.path.join(self.output_dir, output_filename)

            voice_name = (speaker_to_voice_en or {}).get(speaker)
            self._synthesize_segment(
                text=text,
                output_path=output_path,
                language_code=language_code,
                voice_name=voice_name,
                ssml_gender=default_gender,
            )

    def create_dialogue_tts_with_gender_map(self,
                                            json_path: str,
                                            speaker_to_gender: Dict[str, texttospeech.SsmlVoiceGender],
                                            language_code: str = "en-US"):
        data = self._load_transcription(json_path)
        media_filename = self._derive_media_filename(data, json_path)
        segments = data.get("transcription_results", [])
        if not segments:
            return

        for i, segment in enumerate(segments, 1):
            speaker = segment.get("speaker")
            text = segment.get("text", "").strip()
            if not speaker or not text:
                continue
            gender = speaker_to_gender.get(speaker, texttospeech.SsmlVoiceGender.NEUTRAL)
            start_time = segment.get("start_time", 0.0)
            safe_speaker = speaker.replace(' ', '_') if speaker else 'unknown_speaker'
            output_filename = f"{media_filename}_segment_{i:03d}_{safe_speaker}_t{start_time:.1f}.wav"
            output_path = os.path.join(self.output_dir, output_filename)
            self._synthesize_segment(
                text=text,
                output_path=output_path,
                language_code=language_code,
                voice_name=None,
                ssml_gender=gender,
            )

    def create_chinese_dialogue_tts(self,
                                    json_path: str,
                                    speaker_to_voice_zh: Dict[str, str] | None = None,
                                    language_code: str = "cmn-CN",
                                    default_gender: texttospeech.SsmlVoiceGender = texttospeech.SsmlVoiceGender.NEUTRAL):
        """Create Chinese TTS for each segment that has translated text."""
        data = self._load_transcription(json_path)
        media_filename = self._derive_media_filename(data, json_path)
        segments = data.get("transcription_results", [])
        if not segments:
            return

        has_translations = any('translated_text' in s for s in segments)
        if not has_translations:
            return

        for i, segment in enumerate(segments, 1):
            speaker = segment.get("speaker")
            text = segment.get("translated_text", "").strip()
            if not speaker or not text:
                continue

            start_time = segment.get("start_time", 0.0)
            safe_speaker = speaker.replace(' ', '_') if speaker else 'unknown_speaker'
            output_filename = f"{media_filename}_segment_{i:03d}_{safe_speaker}_chinese_t{start_time:.1f}.wav"
            output_path = os.path.join(self.output_dir, output_filename)

            voice_name = (speaker_to_voice_zh or {}).get(speaker)
            self._synthesize_segment(
                text=text,
                output_path=output_path,
                language_code=language_code,
                voice_name=voice_name,
                ssml_gender=default_gender,
            )

    def create_chinese_dialogue_tts_with_gender_map(self,
                                                    json_path: str,
                                                    speaker_to_gender: Dict[str, texttospeech.SsmlVoiceGender],
                                                    language_code: str = "cmn-CN"):
        data = self._load_transcription(json_path)
        media_filename = self._derive_media_filename(data, json_path)
        segments = data.get("transcription_results", [])
        if not segments:
            return
        has_translations = any('translated_text' in s for s in segments)
        if not has_translations:
            return
        for i, segment in enumerate(segments, 1):
            speaker = segment.get("speaker")
            text = segment.get("translated_text", "").strip()
            if not speaker or not text:
                continue
            gender = speaker_to_gender.get(speaker, texttospeech.SsmlVoiceGender.NEUTRAL)
            start_time = segment.get("start_time", 0.0)
            safe_speaker = speaker.replace(' ', '_') if speaker else 'unknown_speaker'
            output_filename = f"{media_filename}_segment_{i:03d}_{safe_speaker}_chinese_t{start_time:.1f}.wav"
            output_path = os.path.join(self.output_dir, output_filename)
            self._synthesize_segment(
                text=text,
                output_path=output_path,
                language_code=language_code,
                voice_name=None,
                ssml_gender=gender,
            )

    def create_combined_dialogue(self,
                                 json_path: str,
                                 speaker_to_voice_en: Dict[str, str] | None = None,
                                 speaker_to_voice_zh: Dict[str, str] | None = None):
        """Create English TTS and, if available, Chinese TTS for the dialogue."""
        self.create_dialogue_tts(json_path, speaker_to_voice_en)
        # For Chinese, only generate if translations are present in the JSON
        self.create_chinese_dialogue_tts(json_path, speaker_to_voice_zh)
