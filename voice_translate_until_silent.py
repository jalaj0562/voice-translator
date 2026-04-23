
import argparse
import time
import tempfile
import os
import numpy as np
import sounddevice as sd
import speech_recognition as sr
from deep_translator import GoogleTranslator
from gtts import gTTS
import playsound

# language map
LANG_MAP = {
    "hindi":"hi","hi":"hi","english":"en","en":"en",
    "tamil":"ta","ta":"ta","telugu":"te","te":"te",
    "marathi":"mr","mr":"mr","bengali":"bn","bn":"bn",
    "gujarati":"gu","gu":"gu","kannada":"kn","kn":"kn",
    "malayalam":"ml","ml":"ml","punjabi":"pa","pa":"pa",
    "odia":"or","or":"or","assamese":"as","as":"as"
}

def resolve_lang(l):
    if not l: return None
    return LANG_MAP.get(l.strip().lower(), l.strip().lower())

def record_until_silent(sample_rate=16000, chunk_duration=0.5,
                        silence_threshold=700, silence_duration=1.0, max_record_seconds=20):
    
    chunk_frames = int(chunk_duration * sample_rate)
    max_chunks = int(max_record_seconds / chunk_duration)
    print("🎙️ Speak now. Recording will stop automatically when you stop speaking.")
    recorded = []
    speaking_started = False
    silent_chunks = 0
    try:
        with sd.InputStream(samplerate=sample_rate, channels=1, dtype='int16') as stream:
            for i in range(max_chunks):
                data, _ = stream.read(chunk_frames)
                # data shape: (chunk_frames, 1)
                arr = data.reshape(-1)
                recorded.append(arr.copy())
                # compute RMS (root mean square)
                rms = np.sqrt(np.mean(arr.astype(np.float32)**2))
                # debug: print(f"rms={rms:.1f}")
                if rms > silence_threshold:
                    speaking_started = True
                    silent_chunks = 0
                else:
                    if speaking_started:
                        silent_chunks += 1
                        if silent_chunks * chunk_duration >= silence_duration:
                            break
                # continue listening
    except Exception as e:
        raise RuntimeError(f"Recording failed: {e}")

    if not recorded:
        return np.array([], dtype=np.int16), sample_rate
    audio_np = np.concatenate(recorded)
    return audio_np.astype(np.int16), sample_rate

def numpy_to_audio_data(np_audio, sample_rate):
    """
    Convert numpy int16 array to speech_recognition.AudioData
    """
    if np_audio.size == 0:
        return None
    # frame_data must be bytes
    frame_data = np_audio.tobytes()
    sample_width = 2  # int16 -> 2 bytes
    return sr.AudioData(frame_data, sample_rate, sample_width)

def recognize_audio(audio_data, src_lang=None):
    r = sr.Recognizer()
    if audio_data is None:
        raise RuntimeError("No audio recorded.")
    try:
        lang_param = f"{src_lang}-IN" if src_lang and len(src_lang)==2 else (src_lang or "en-IN")
        print("🧠 Recognizing...")
        text = r.recognize_google(audio_data, language=lang_param)
        print("🗣️ Recognized:", text)
        return text
    except sr.UnknownValueError:
        raise RuntimeError("Could not understand audio.")
    except sr.RequestError as e:
        raise RuntimeError(f"Speech recognition request error: {e}")

def translate_text(text, dest):
    print(f"🌐 Translating to {dest} ...")
    translated = GoogleTranslator(source='auto', target=dest).translate(text)
    print("💬 Translated:", translated)
    return translated

def speak_text(text, lang_code):
    print("🔊 Speaking translation...")
    fd, path = tempfile.mkstemp(suffix=".mp3")
    os.close(fd)
    try:
        tts = gTTS(text=text, lang=lang_code)
        tts.save(path)
        playsound.playsound(path)
    finally:
        time.sleep = time.sleep if hasattr(time, "sleep") else lambda s: None
        time.sleep(0.2)
        try:
            os.remove(path)
        except Exception:
            pass

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--src", "-s", default=None, help="source language code e.g., hi or en")
    parser.add_argument("--to", "-t", required=True, help="target language code e.g., te or mr")
    parser.add_argument("--threshold", type=int, default=700, help="silence threshold (lower->more sensitive)")
    parser.add_argument("--silence", type=float, default=1.0, help="seconds of silence to stop recording")
    parser.add_argument("--max", type=float, default=20.0, help="max seconds to record")
    args = parser.parse_args()

    src = resolve_lang(args.src)
    dest = resolve_lang(args.to)
    if not dest:
        print("Unknown target language:", args.to)
        return

    try:
        np_audio, sr_rate = record_until_silent(
            sample_rate=16000,
            chunk_duration=0.5,
            silence_threshold=args.threshold,
            silence_duration=args.silence,
            max_record_seconds=args.max
        )
        audio_data = numpy_to_audio_data(np_audio, sr_rate)
        recognized = recognize_audio(audio_data, src)
        translated = translate_text(recognized, dest)
        speak_text(translated, dest)
        print("✅ Done.")
    except Exception as e:
        print("Error:", e)

if __name__ == "__main__":
    main()
