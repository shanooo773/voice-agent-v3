import sounddevice as sd
import numpy as np
from scipy.io.wavfile import write

SAMPLE_RATE = 16000  
CHANNELS = 1
DURATION = 5        
OUTPUT_FILE = "mic_test.wav"

def main():
    print(f"Recording {DURATION} seconds of audio from default microphone...")
    print("Speak after the beep.")
    sd.sleep(500)
    print(">>> Recording now...")
    audio = sd.rec(
        int(DURATION * SAMPLE_RATE),
        samplerate=SAMPLE_RATE,
        channels=CHANNELS,
        dtype="float32",
    )
    sd.wait()
    print("Recording finished, saving to", OUTPUT_FILE)

    audio_int16 = np.int16(audio.squeeze() * 32767)
    write(OUTPUT_FILE, SAMPLE_RATE, audio_int16)
    print("Saved:", OUTPUT_FILE)

if __name__ == "__main__":
    main()