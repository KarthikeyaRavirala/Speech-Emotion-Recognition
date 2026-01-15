"""
Speech Emotion Recognition Project

## Contributors to this project:

<b>
<li>Umesh Chandra Sakinala - 21BCE1782
<li>Sujan Kumar Sollety - 21BCE5667
<li>Harshith Simha Gurram - 21BCE5653
<li>Pulipaka Phani Meghana - 21BCE1345
<li>Pandithradhyula Soumya - 21BCE1424
</b>
"""

import pandas as pd
import numpy as np
import os
import sys
import librosa
import librosa.display
import seaborn as sns
import matplotlib.pyplot as plt
from sklearn.preprocessing import StandardScaler, OneHotEncoder
from sklearn.metrics import confusion_matrix, classification_report
from sklearn.model_selection import train_test_split
import warnings
import json
import zipfile

# Suppress warnings
if not sys.warnoptions:
    warnings.simplefilter("ignore")
warnings.filterwarnings("ignore", category=DeprecationWarning)

# Try to import deep learning libraries
try:
    import tensorflow as tf
    from tensorflow import keras
    from tensorflow.keras.callbacks import ReduceLROnPlateau
    from tensorflow.keras.models import Sequential
    from tensorflow.keras.layers import Dense, Conv1D, MaxPooling1D, Flatten, Dropout, BatchNormalization
    from tensorflow.keras.utils import to_categorical
    print("TensorFlow and Keras imported successfully")
except ImportError as e:
    print(f"Error importing TensorFlow/Keras: {e}")
    print("Please install TensorFlow with: pip install tensorflow")
    sys.exit(1)

# Define paths for datasets (update these paths to match your local setup)
# These paths need to be updated based on where you have the datasets locally
Ravdess = r"./voices"  # Updated to point to the voices directory
Crema = r"./Crema"          # Update this path to your local Crema dataset
Tess = r"./Tess"            # Update this path to your local Tess dataset
Savee = r"./Savee"          # Update this path to your local Savee dataset

# Check if dataset directories exist
def check_dataset_paths():
    datasets = {"RAVDESS": Ravdess, "Crema": Crema, "Tess": Tess, "Savee": Savee}
    for name, path in datasets.items():
        if os.path.exists(path):
            print(f"{name} dataset path exists: {path}")
        else:
            print(f"Warning: {name} dataset path does not exist: {path}")
            print(f"Please update the path for {name} dataset in the code")

# Function to create DataFrames for each dataset
def create_dataframes():
    # Initialize empty lists to store data
    file_emotion = []
    file_path = []
    
    # 1. Ravdess DataFrame
    if os.path.exists(Ravdess):
        print("Processing RAVDESS dataset...")
        try:
            # For RAVDESS, we need to look inside the audio_speech_actors_01-24 directory
            ravdess_main_path = os.path.join(Ravdess, "audio_speech_actors_01-24")
            if not os.path.exists(ravdess_main_path):
                ravdess_main_path = Ravdess  # Fallback to the main directory
            
            ravdess_directory_list = os.listdir(ravdess_main_path)
            actor_count = 0
            
            for dir in ravdess_directory_list:
                dir_path = os.path.join(ravdess_main_path, dir)
                if os.path.isdir(dir_path):
                    try:
                        actor_files = os.listdir(dir_path)
                        for file in actor_files:
                            if file.endswith('.wav'):
                                part = file.split('.')[0]
                                part = part.split('-')
                                # third part in each file represents the emotion associated to that file.
                                file_emotion.append(int(part[2]))
                                file_path.append(os.path.join(ravdess_main_path, dir, file))
                        actor_count += 1
                        if actor_count >= 5:  # Limit to first 5 actors for testing
                            break
                    except Exception as e:
                        print(f"Error processing directory {dir}: {e}")
                        continue

            # dataframe for emotion of files
            emotion_df = pd.DataFrame(file_emotion, columns=['Emotions'])

            # dataframe for path of files.
            path_df = pd.DataFrame(file_path, columns=['Path'])
            Ravdess_df = pd.concat([emotion_df, path_df], axis=1)

            # changing integers to actual emotions.
            Ravdess_df.Emotions.replace({1:'neutral', 2:'calm', 3:'happy', 4:'sad', 5:'angry', 6:'fear', 7:'disgust', 8:'surprise'}, inplace=True)
            print("RAVDESS DataFrame created successfully")
            print(f"Total files processed: {len(Ravdess_df)}")
            print(Ravdess_df.head())
            return Ravdess_df
        except Exception as e:
            print(f"Error processing RAVDESS dataset: {e}")
            return pd.DataFrame(columns=['Emotions', 'Path'])
    else:
        print("RAVDESS dataset path not found")
        return pd.DataFrame(columns=['Emotions', 'Path'])
    
# Return the dataframe(s) - for now just RAVDESS as example

# Data Visualization Functions
def create_waveplot(data, sr, e):
    plt.figure(figsize=(10, 3))
    plt.title('Waveplot for audio with {} emotion'.format(e), size=15)
    librosa.display.waveshow(data, sr=sr)
    plt.show()

def create_spectrogram(data, sr, e):
    # stft function converts the data into short term fourier transform
    X = librosa.stft(data)
    Xdb = librosa.amplitude_to_db(abs(X))
    plt.figure(figsize=(12, 3))
    plt.title('Spectrogram for audio with {} emotion'.format(e), size=15)
    librosa.display.specshow(Xdb, sr=sr, x_axis='time', y_axis='hz')
    plt.colorbar()

# Feature Extraction Functions
def extract_features(data, sample_rate):
    # ZCR
    result = np.array([])
    zcr = np.mean(librosa.feature.zero_crossing_rate(y=data).T, axis=0)
    result=np.hstack((result, zcr)) # stacking horizontally

    # Chroma_stft
    stft = np.abs(librosa.stft(data))
    chroma_stft = np.mean(librosa.feature.chroma_stft(S=stft, sr=sample_rate).T, axis=0)
    result = np.hstack((result, chroma_stft)) # stacking horizontally

    # MFCC
    mfcc = np.mean(librosa.feature.mfcc(y=data, sr=sample_rate).T, axis=0)
    result = np.hstack((result, mfcc)) # stacking horizontally

    # Root Mean Square Value
    rms = np.mean(librosa.feature.rms(y=data).T, axis=0)
    result = np.hstack((result, rms)) # stacking horizontally

    # MelSpectogram
    mel = np.mean(librosa.feature.melspectrogram(y=data, sr=sample_rate).T, axis=0)
    result = np.hstack((result, mel)) # stacking horizontally

    return result

def get_features(path):
    try:
        # duration and offset are used to take care of the no audio in start and the ending of each audio files as seen above.
        data, sample_rate = librosa.load(path, duration=2.5, offset=0.6)
        # without augmentation
        res1 = extract_features(data, sample_rate)
        return res1
    except Exception as e:
        print(f"Error extracting features from {path}: {e}")
        return None

# Main execution
if __name__ == "__main__":
    print("Speech Emotion Recognition Project")
    print("=" * 40)
    
    # Check dataset paths
    check_dataset_paths()
    
    # Create dataframes
    data_path = create_dataframes()
    
    if not data_path.empty:
        # Display emotion distribution
        print("\nEmotion Distribution:")
        print(data_path['Emotions'].value_counts())
        
        # Plot emotion distribution
        plt.figure(figsize=(10, 6))
        plt.title('Count of Emotions', size=16)
        sns.countplot(data=data_path, x='Emotions')
        plt.ylabel('Count', size=12)
        plt.xlabel('Emotions', size=12)
        plt.xticks(rotation=45)
        plt.tight_layout()
        plt.show()
        
        # Example of feature extraction (if we have data)
        print("\nExtracting features from sample files...")
        X, Y = [], []
        sample_size = min(10, len(data_path))  # Limit to 10 samples for testing
        
        for i in range(sample_size):
            path = data_path.iloc[i]['Path']
            emotion = data_path.iloc[i]['Emotions']
            feature = get_features(path)
            if feature is not None:
                X.append(feature)
                Y.append(emotion)
        
        if X and Y:
            print(f"Successfully extracted features from {len(X)} files")
            Features = pd.DataFrame(X)
            Features['labels'] = Y
            print("Features DataFrame created")
            print(Features.head())
        else:
            print("No features extracted successfully")
    else:
        print("No data available to process")
        print("Please ensure you have downloaded and extracted the datasets to the correct paths")