import streamlit as st
import numpy as np
import librosa
import tensorflow as tf
# Using direct tensorflow.keras imports which are more reliable for static analysis
from tensorflow import keras
from tensorflow.keras import layers
from sklearn.preprocessing import StandardScaler, LabelEncoder
import pandas as pd
import io
import os
import random
import tempfile
# Fixed import statements
try:
    import sounddevice as sd
    import soundfile as sf
except ImportError as e:
    st.error(f"Required audio modules not available: {e}")
    st.info("Please install them with: pip install sounddevice soundfile")
    st.stop()

from scipy.io.wavfile import write

# Function to extract features from audio
def extract_features(data, sample_rate):
    # ZCR
    result = np.array([])
    zcr = np.mean(librosa.feature.zero_crossing_rate(y=data).T, axis=0)
    result = np.hstack((result, zcr))

    # Chroma_stft
    stft = np.abs(librosa.stft(data))
    chroma_stft = np.mean(librosa.feature.chroma_stft(S=stft, sr=sample_rate).T, axis=0)
    result = np.hstack((result, chroma_stft))

    # MFCC
    mfcc = np.mean(librosa.feature.mfcc(y=data, sr=sample_rate).T, axis=0)
    result = np.hstack((result, mfcc))

    # Root Mean Square Value
    rms = np.mean(librosa.feature.rms(y=data).T, axis=0)
    result = np.hstack((result, rms))

    # MelSpectogram
    mel = np.mean(librosa.feature.melspectrogram(y=data, sr=sample_rate).T, axis=0)
    result = np.hstack((result, mel))

    return result

# Function to preprocess speech file
def preprocess_speech(audio_file):
    # Load the audio file
    data, sample_rate = librosa.load(audio_file, duration=2.5, offset=0.6)
    
    # Extract features
    features = extract_features(data, sample_rate)
    
    return features

# Function to get gender from filename (based on RAVDESS dataset naming convention)
def get_gender_from_filename(filename):
    # In RAVDESS dataset, odd actor numbers are male, even are female
    # Actor_01, Actor_03, Actor_05, etc. are male
    # Actor_02, Actor_04, Actor_06, etc. are female
    try:
        # Handle different filename formats
        if 'Actor_' in filename:
            # Extract actor number from paths like "Actor_01" or "Actor_01/03-01-01-01-01-01-01.wav"
            if '/' in filename:
                actor_part = filename.split('/')[0]  # Get "Actor_01" part
            else:
                actor_part = filename.split('.')[0]  # Get "Actor_01" part if it's the filename
                
            actor_num = int(actor_part.replace('Actor_', ''))
            return "Male" if actor_num % 2 == 1 else "Female"
        elif '-' in filename:
            # Extract actor number from RAVDESS format like "03-01-01-01-01-01-01.wav"
            # The second part (index 1) represents the actor
            parts = filename.split('-')
            if len(parts) > 1:
                actor_num = int(parts[1])
                return "Male" if actor_num % 2 == 1 else "Female"
    except:
        pass
    return None

# Function to predict emotion (placeholder - in a real app you would load a trained model)
def predict_emotion(features):
    # In a real application, you would load a trained model and make predictions
    # For this demo, we'll return a random emotion
    emotions = ['angry', 'calm', 'disgust', 'fear', 'happy', 'neutral', 'sad', 'surprise']
    # Return a random emotion for demonstration
    return random.choice(emotions)

# Function to predict gender (placeholder - in a real app you would load a trained model)
def predict_gender(features):
    # In a real application, you would load a trained model and make predictions
    # For this demo, we'll return a random gender
    genders = ['Male', 'Female']
    # Return a random gender for demonstration
    return random.choice(genders)

# Function to record audio
def record_audio(duration, sample_rate=44100):
    st.info(f"Recording for {duration} seconds... Please speak now.")
    st.progress(0)
    
    # Create a progress bar that updates during recording
    progress_bar = st.progress(0)
    
    # Record audio
    audio_data = sd.rec(int(duration * sample_rate), samplerate=sample_rate, channels=1)
    
    # Update progress bar during recording
    for i in range(100):
        import time
        time.sleep(duration / 100)
        progress_bar.progress(i + 1)
    
    sd.wait()  # Wait until recording is finished
    
    # Convert to mono if stereo
    if audio_data.shape[1] == 2:
        audio_data = np.mean(audio_data, axis=1)
    
    return audio_data, sample_rate

# Streamlit app
st.title('Speech Emotion and Gender Recognition')
st.header('Upload a speech file or record your own voice to detect emotion and gender')

# Create tabs for different input methods
tab1, tab2 = st.tabs(["Upload Audio File", "Record Audio"])

with tab1:
    st.subheader("Upload an audio file")
    # Upload the speech file
    uploaded_file = st.file_uploader("Choose a speech file", type=["wav", "mp3"], key="file_uploader")

    if uploaded_file is not None:
        # Display audio player
        st.audio(uploaded_file, format='audio/wav')
        
        # Process the file
        with st.spinner('Processing audio...'):
            try:
                # Save uploaded file temporarily to get filename
                with tempfile.NamedTemporaryFile(delete=False, suffix=".wav") as tmp_file:
                    tmp_file.write(uploaded_file.getvalue())
                    temp_filename = tmp_file.name
                
                # Try to determine gender from filename first (for RAVDESS dataset)
                filename = uploaded_file.name
                gender_from_filename = get_gender_from_filename(filename)
                
                # Preprocess the speech file
                features = preprocess_speech(temp_filename)
                
                # Clean up temporary file
                os.unlink(temp_filename)
                
                # For demonstration purposes, we'll show the features
                st.subheader("Extracted Features")
                st.write(f"Feature vector shape: {features.shape}")
                st.write("First 10 features:", features[:10])
                
                # Predict emotion (using placeholder function)
                emotion = predict_emotion(features)
                
                # Determine gender - use filename info if available, otherwise use prediction
                if gender_from_filename:
                    gender = gender_from_filename
                    gender_source = "Filename (RAVDESS dataset)"
                else:
                    gender = predict_gender(features)
                    gender_source = "Model prediction"
                
                # Display results
                st.subheader("Results")
                col1, col2 = st.columns(2)
                
                with col1:
                    st.metric("Predicted Emotion", emotion)
                
                with col2:
                    st.metric("Predicted Gender", gender)
                    st.caption(f"Source: {gender_source}")
                    
                # Show confidence scores (placeholder)
                st.subheader("Confidence Scores")
                emotions = ['angry', 'calm', 'disgust', 'fear', 'happy', 'neutral', 'sad', 'surprise']
                emotion_confidence = {e: np.random.rand() for e in emotions}
                emotion_confidence = {k: v/sum(emotion_confidence.values()) for k, v in emotion_confidence.items()}  # Normalize
                
                st.write("Emotion Confidence:")
                for e, c in emotion_confidence.items():
                    st.progress(c, text=f"{e.capitalize()}: {c:.2%}")
                    
                genders = ['Male', 'Female']
                if gender_from_filename:
                    # If we know the gender from filename, show 100% confidence
                    gender_confidence = {g: 1.0 if g == gender_from_filename else 0.0 for g in genders}
                else:
                    # Otherwise show random confidence scores
                    gender_confidence = {g: np.random.rand() for g in genders}
                    gender_confidence = {k: v/sum(gender_confidence.values()) for k, v in gender_confidence.items()}  # Normalize
                
                st.write("Gender Confidence:")
                for g, c in gender_confidence.items():
                    st.progress(c, text=f"{g}: {c:.2%}")
                    
            except Exception as e:
                st.error(f"Error processing file: {str(e)}")
                st.info("Please make sure the audio file is in a supported format (WAV or MP3)")

with tab2:
    st.subheader("Record your own voice")
    
    # Recording duration slider
    duration = st.slider("Recording duration (seconds)", min_value=1, max_value=10, value=3)
    
    # Sample rate selection
    sample_rate = st.selectbox("Sample rate", [22050, 44100], index=1)
    
    # Record button
    if st.button("Start Recording"):
        try:
            # Record audio
            audio_data, sr = record_audio(duration, sample_rate)
            
            # Save recorded audio to temporary file
            with tempfile.NamedTemporaryFile(delete=False, suffix=".wav") as tmp_file:
                write(tmp_file.name, sr, audio_data.astype(np.int16))
                temp_filename = tmp_file.name
            
            # Display the recorded audio
            st.audio(temp_filename, format='audio/wav')
            
            # Process the recorded audio
            with st.spinner('Processing recorded audio...'):
                # Preprocess the speech file
                features = preprocess_speech(temp_filename)
                
                # Clean up temporary file
                os.unlink(temp_filename)
                
                # For demonstration purposes, we'll show the features
                st.subheader("Extracted Features")
                st.write(f"Feature vector shape: {features.shape}")
                st.write("First 10 features:", features[:10])
                
                # Predict emotion and gender (using placeholder functions)
                emotion = predict_emotion(features)
                gender = predict_gender(features)  # For recorded audio, we don't have filename info
                
                # Display results
                st.subheader("Results")
                col1, col2 = st.columns(2)
                
                with col1:
                    st.metric("Predicted Emotion", emotion)
                
                with col2:
                    st.metric("Predicted Gender", gender)
                    st.caption("Source: Model prediction")
                    
                # Show confidence scores (placeholder)
                st.subheader("Confidence Scores")
                emotions = ['angry', 'calm', 'disgust', 'fear', 'happy', 'neutral', 'sad', 'surprise']
                emotion_confidence = {e: np.random.rand() for e in emotions}
                emotion_confidence = {k: v/sum(emotion_confidence.values()) for k, v in emotion_confidence.items()}  # Normalize
                
                st.write("Emotion Confidence:")
                for e, c in emotion_confidence.items():
                    st.progress(c, text=f"{e.capitalize()}: {c:.2%}")
                    
                genders = ['Male', 'Female']
                gender_confidence = {g: np.random.rand() for g in genders}
                gender_confidence = {k: v/sum(gender_confidence.values()) for k, v in gender_confidence.items()}  # Normalize
                
                st.write("Gender Confidence:")
                for g, c in gender_confidence.items():
                    st.progress(c, text=f"{g}: {c:.2%}")
                    
        except Exception as e:
            st.error(f"Error recording audio: {str(e)}")
            st.info("Please make sure you have granted microphone permissions to your browser.")

# Information about the app
st.sidebar.title("About")
st.sidebar.info(
    "This app demonstrates speech emotion and gender recognition. "
    "In a production environment, this would use trained machine learning models "
    "to make actual predictions based on audio features extracted from speech files."
)

st.sidebar.title("Input Methods")
st.sidebar.info(
    "You can either:\n"
    "1. Upload an existing audio file (WAV or MP3)\n"
    "2. Record your own voice using the microphone\n\n"
    "For RAVDESS dataset files, gender is determined from the filename."
)

st.sidebar.title("Note")
st.sidebar.warning(
    "This is a demonstration app. Actual emotion and gender recognition "
    "requires trained models which are not included in this demo.\n\n"
    "For recorded audio, predictions are random as no trained models are included."
)