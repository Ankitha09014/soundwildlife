import os
import librosa
import numpy as np
from tensorflow.keras.models import load_model

# Load your trained model
model = load_model("/content/drive/MyDrive/animal_sound.h5")

# Make sure your CLASSES list is the same as training
DATASET_PATH = "/content/drive/MyDrive/Animal-Soundprepros"
CLASSES = sorted(os.listdir(DATASET_PATH))

# Function to convert audio to Mel-spectrogram (same as training)
def audio_to_mel(path, max_pad_len=128):
    y, sr = librosa.load(path, sr=22050, duration=5)  # 5 sec
    mel = librosa.feature.melspectrogram(y=y, sr=sr, n_mels=128)
    mel_db = librosa.power_to_db(mel, ref=np.max)

    # Pad or truncate
    if mel_db.shape[1] < max_pad_len:
        pad_width = max_pad_len - mel_db.shape[1]
        mel_db = np.pad(mel_db, pad_width=((0, 0), (0, pad_width)), mode='constant')
    else:
        mel_db = mel_db[:, :max_pad_len]

    return mel_db

# Preprocess for prediction
def preprocess_audio(file_path):
    mel = audio_to_mel(file_path)
    mel = mel.reshape(1, 128, 128, 1) / 255.0
    return mel

# Predict function
def predict_animal(file_path):
    mel = preprocess_audio(file_path)
    pred = model.predict(mel)
    idx = np.argmax(pred)
    return CLASSES[idx], pred[0][idx]

# Example usage"
test_file = "/content/bear-191995.mp3"
animal, confidence = predict_animal(test_file)

print(f"Predicted: {animal} ({confidence*100:.2f}%)")
