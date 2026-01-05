import os
import json
from datetime import datetime
from typing import List, Dict, Any
from dotenv import load_dotenv
from google.cloud import translate_v2 as translate

# Load environment variables
load_dotenv()


class TranslationService:
    """
    A class to translate text using Google Cloud Translation API.
    Converts English dialogue to Chinese (Simplified).
    """

    def __init__(self):
        """Initialize the Google Cloud Translation client."""
        # Set up Google Cloud credentials from service account file
        credentials_path = os.getenv('GOOGLE_CLOUD_API_KEY')
        if not credentials_path or not os.path.exists(credentials_path):
            raise ValueError(
                "GOOGLE_CLOUD_API_KEY not found or path is invalid. "
                "Please set it to the path of your Google Cloud service account JSON file."
            )
        os.environ['GOOGLE_APPLICATION_CREDENTIALS'] = credentials_path
        
        # Initialize the translation client
        self.translate_client = translate.Client()
        
        # Set source and target languages
        self.source_language = 'en'  # English
        self.target_language = 'zh'  # Chinese (Simplified)

    def translate_text(self, text: str) -> Dict[str, str]:
        """
        Translate a single text string from English to Chinese.
        
        Args:
            text (str): Text to translate
            
        Returns:
            Dict[str, str]: Dictionary containing original text, translated text, and detected language
        """
        if not text or not text.strip():
            return {
                'original_text': text,
                'translated_text': text,
                'detected_language': None,
                'confidence': 0.0
            }
        
        try:
            # Perform translation
            result = self.translate_client.translate(
                text,
                source_language=self.source_language,
                target_language=self.target_language
            )
            
            return {
                'original_text': text,
                'translated_text': result['translatedText'],
                'detected_language': result.get('detectedSourceLanguage', self.source_language),
                'confidence': 1.0  # Google Translate doesn't provide confidence scores
            }
            
        except Exception as e:
            print(f"Warning: Translation failed for text: {text[:50]}... Error: {e}")
            return {
                'original_text': text,
                'translated_text': text,  # Return original text if translation fails
                'detected_language': None,
                'confidence': 0.0
            }

    def translate_transcription_segments(self, transcription_results: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
        """
        Translate all text segments in the transcription results.
        
        Args:
            transcription_results (List[Dict[str, Any]]): List of transcription segments
            
        Returns:
            List[Dict[str, Any]]: Transcription segments with added translation fields
        """
        if not transcription_results:
            return transcription_results
        
        print(f"Translating {len(transcription_results)} segments from English to Chinese...")
        
        translated_results = []
        
        for i, segment in enumerate(transcription_results, 1):
            # Copy the original segment
            translated_segment = segment.copy()
            
            # Get the original text
            original_text = segment.get('text', '')
            
            if original_text:
                print(f"  Translating segment {i}/{len(transcription_results)}: {original_text[:50]}...")
                
                # Translate the text
                translation_result = self.translate_text(original_text)
                
                # Add translation fields to the segment
                translated_segment['original_text'] = translation_result['original_text']
                translated_segment['translated_text'] = translation_result['translated_text']
                translated_segment['detected_language'] = translation_result['detected_language']
                translated_segment['translation_confidence'] = translation_result['confidence']
                
                print(f"    → {translation_result['translated_text'][:50]}...")
            else:
                # Handle empty text
                translated_segment['original_text'] = original_text
                translated_segment['translated_text'] = original_text
                translated_segment['detected_language'] = None
                translated_segment['translation_confidence'] = 0.0
            
            translated_results.append(translated_segment)
        
        print("✅ Translation completed!")
        return translated_results

    def create_translated_output_files(self, json_data: Dict[str, Any], output_dir: str, media_filename: str):
        """
        Create translated output files (both TXT and JSON) with Chinese translations.
        
        Args:
            json_data (Dict[str, Any]): Transcription data with translations
            output_dir (str): Output directory path
            media_filename (str): Base filename for the media file
        """
        # Create Chinese translation output filenames
        chinese_txt_filename = f"{media_filename}_transcription_chinese.txt"
        chinese_json_filename = f"{media_filename}_transcription_chinese.json"
        chinese_txt_path = os.path.join(output_dir, chinese_txt_filename)
        chinese_json_path = os.path.join(output_dir, chinese_json_filename)
        
        transcription_results = json_data.get('transcription_results', [])
        
        # Create Chinese TXT file
        with open(chinese_txt_path, 'w', encoding='utf-8') as f:
            # Write header
            f.write("=" * 80 + "\n")
            f.write(f"中文翻译转录报告 (CHINESE TRANSLATION TRANSCRIPTION REPORT)\n")
            f.write(f"媒体文件 (Media File): {json_data.get('media_file', 'Unknown')}\n")
            f.write(f"生成时间 (Generated): {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}\n")
            f.write("=" * 80 + "\n\n")

            # Write summary
            total_segments = len(transcription_results)
            if total_segments > 0:
                speakers = set(result['speaker'] for result in transcription_results)
                total_duration = max(result['end_time'] for result in transcription_results)
                avg_confidence = sum(result['confidence'] for result in transcription_results) / total_segments

                f.write("摘要 (SUMMARY):\n")
                f.write(f"  总段落数 (Total Segments): {total_segments}\n")
                f.write(f"  检测到的说话者 (Speakers Detected): {len(speakers)} ({', '.join(sorted(speakers))})\n")
                f.write(f"  总时长 (Total Duration): {self._format_time(total_duration)}\n")
                f.write(f"  平均置信度 (Average Confidence): {avg_confidence:.2%}\n")
                f.write("\n" + "-" * 80 + "\n\n")

            # Write detailed transcription with translations
            f.write("详细转录 (DETAILED TRANSCRIPTION):\n\n")

            for i, result in enumerate(transcription_results, 1):
                f.write(f"[{i:03d}] {result['speaker']}\n")
                f.write(f"      时间 (Time): {self._format_time(result['start_time'])} - {self._format_time(result['end_time'])}\n")
                f.write(f"      置信度 (Confidence): {result['confidence']:.2%}\n")
                f.write(f"      字数 (Words): {result['word_count']}\n")
                f.write(f"      英文原文 (Original): {result.get('original_text', result['text'])}\n")
                f.write(f"      中文翻译 (Chinese): {result.get('translated_text', result['text'])}\n")
                f.write("\n")

            # Write chronological transcript with both languages
            f.write("\n" + "=" * 80 + "\n")
            f.write("按时间顺序的转录 (CHRONOLOGICAL TRANSCRIPT):\n")
            f.write("=" * 80 + "\n\n")

            for result in transcription_results:
                f.write(f"[{self._format_time(result['start_time'])}] {result['speaker']}:\n")
                f.write(f"  EN: {result.get('original_text', result['text'])}\n")
                f.write(f"  中文: {result.get('translated_text', result['text'])}\n\n")

        # Create Chinese JSON file
        with open(chinese_json_path, 'w', encoding='utf-8') as f:
            json.dump(json_data, f, indent=2, ensure_ascii=False)

        print(f"✅ Chinese translation files created:")
        print(f"   Text output: {chinese_txt_path}")
        print(f"   JSON output: {chinese_json_path}")

    def _format_time(self, seconds):
        """Convert seconds to HH:MM:SS format."""
        hours = int(seconds // 3600)
        minutes = int((seconds % 3600) // 60)
        secs = int(seconds % 60)
        return f"{hours:02d}:{minutes:02d}:{secs:02d}"
