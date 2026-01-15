# Speech Emotion Recognition Project

This project implements a speech emotion recognition system using deep learning techniques to classify emotions in spoken language.

## Project Overview

The system can classify emotions in speech into categories such as:
- Angry
- Fear
- Disgust
- Sad
- Surprise
- Happy
- Calm
- Neutral

## Requirements

All required packages are listed in `requirements.txt`:
- pandas
- numpy
- librosa
- seaborn
- matplotlib
- scikit-learn
- tensorflow

## Installation

1. Install the required packages:
   ```bash
   pip install -r requirements.txt
   ```

## Dataset

The project currently works with the RAVDESS dataset which should be placed in the `voices` directory. The dataset structure should be:
```
voices/
└── audio_speech_actors_01-24/
    ├── Actor_01/
    ├── Actor_02/
    └── ...
```

## Running the Project

To run the speech emotion recognition script:
```bash
python speech_emotion_recognition.py
```

## Contributors

- Umesh Chandra Sakinala - 21BCE1782
- Sujan Kumar Sollety - 21BCE5667
- Harshith Simha Gurram - 21BCE5653
- Pulipaka Phani Meghana - 21BCE1345
- Pandithradhyula Soumya - 21BCE1424