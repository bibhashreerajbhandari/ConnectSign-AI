# ConnectSign AI – Turning Gestures into Communication

ConnectSign AI is a real-time, webcam-based sign language recognition and communication system developed using Artificial Intelligence, Machine Learning and Computer Vision.

The application recognises selected **Indian Sign Language (ISL) words** and **American Sign Language (ASL) alphabet gestures**, converts recognised gestures into text, and provides sentence construction, multilingual translation and text-to-speech functionality.

The project aims to reduce communication barriers between people who use sign language and individuals who do not understand it, making everyday communication more accessible.

---

## Demo

Screenshots of the application:

![ConnectSign landing page](screenshots/landing.png)

![ConnectSign dashboard](screenshots/app.png)

---

## What it does

- **Real-time gesture recognition:** Detects hand gestures through a webcam.
- **ISL word recognition:** Recognises selected Indian Sign Language words using an LSTM-based deep learning model.
- **ASL alphabet recognition:** Recognises static American Sign Language alphabet letters using hand landmark classification.
- **Dynamic J and Z recognition:** Uses a separate sequence-based model to recognise the movement-dependent ASL letters J and Z.
- **Sentence construction:** Combines recognised words and letters into sentences.
- **Candidate suggestions:** Provides alternative letter predictions to help users correct ambiguous recognition results.
- **Multilingual translation:** Translates generated sentences into 20 supported languages.
- **Text-to-speech:** Converts recognised or translated text into spoken audio.

---

## Recognition modules

ConnectSign AI uses three recognition components.

### 1. ISL Word Recognition – LSTM

The ISL word recognition module uses a Long Short-Term Memory (LSTM) neural network to recognise selected sign language words.

- Model: LSTM
- Model file: `isl_lstm_model.keras`
- Label file: `labels.npy`
- Sequence length: 20 frames
- Features per frame: 126

The system collects hand landmark coordinates across multiple video frames and passes the sequence to the trained model for prediction.

The model recognises temporal patterns in gestures rather than relying on a single static image.

### 2. ASL Alphabet Recognition – Landmark Classification

The ASL alphabet module recognises static hand gestures representing alphabet letters.

- Model file: `asl_landmark_model.pkl`
- Input features: 63
- Hand landmarks: 21
- Coordinates per landmark: X, Y and Z

MediaPipe extracts the 21 landmarks from the hand. Their coordinates are normalised and passed to the trained machine learning classifier.

The classifier predicts the most likely alphabet letter using probability scores and stability checks.

The static classifier handles 24 letters. J and Z are handled separately because they require movement.

### 3. Dynamic J/Z Recognition

In American Sign Language, the letters J and Z involve hand movement. A static image classifier cannot fully capture these movements.

To address this, a separate sequence-based model was developed.

- Model file: `jz_sequence_model.keras`
- Label file: `jz_labels.npy`
- Sequence length: 30 frames
- Features per frame: 63
- Classes: J, Z and OTHER

The model analyses a sequence of hand landmark coordinates to distinguish the movement patterns associated with J and Z.

The additional OTHER class helps distinguish these gestures from movements that do not represent either letter.

---

## How it works

1. **Webcam input:** OpenCV captures live video from the user's camera.
2. **Hand detection:** MediaPipe detects hand landmarks from the video frames.
3. **Landmark extraction:** The system extracts three-dimensional X, Y and Z coordinates.
4. **Preprocessing:** Coordinates are centred and normalised to reduce variations caused by hand position and size.
5. **Model selection:** The input is passed to the appropriate recognition component:
   - ISL words → LSTM model.
   - Static ASL letters → Landmark classifier.
   - Dynamic J/Z → Sequence-based model.
6. **Prediction stabilisation:** Confidence thresholds and prediction histories help reduce unstable predictions.
7. **Sentence construction:** Recognised words and letters can be confirmed and combined into a sentence.
8. **Translation and speech:** The sentence can be translated into a selected language and converted into spoken audio.

---

## Translation and Speech

### Multilingual Translation

The application supports translation into 20 languages:

English, Hindi, Marathi, Bengali, Tamil, Malayalam, Gujarati, Urdu, Punjabi, Nepali, Spanish, French, German, Arabic, Chinese, Japanese, Korean, Thai, Russian and Portuguese.

The generated sentence is sent to a translation service and the translated result is displayed on the dashboard.

### Text-to-Speech

The application uses **Google Text-to-Speech (gTTS)** to convert text into audio.

Users can listen to the generated sentence, helping people who do not understand sign language communicate more easily.

---

## Technologies Used

| Area | Technologies |
|---|---|
| Programming language | Python |
| Computer vision | OpenCV |
| Hand tracking | MediaPipe |
| Deep learning | TensorFlow / Keras |
| Sequence recognition | LSTM |
| Machine learning | Scikit-learn |
| Model storage | Joblib, NumPy |
| Backend | Flask, Flask-CORS |
| Frontend | HTML, CSS, JavaScript |
| Translation | Translation API |
| Text-to-speech | gTTS |
| Development environment | Visual Studio Code |

---

## Dataset and Preprocessing

The project uses separate datasets for ISL word recognition and ASL alphabet recognition.

### ISL Dataset

The ISL word recognition dataset consists of recorded gesture sequences collected using a webcam.

The `collect_sequences.py` script is used to collect gesture samples.

The recorded sequences are processed into normalised hand landmark arrays and used to train the LSTM model.

Each frame contains 126 numerical features representing the landmarks of both hands.

### ASL Dataset

The ASL alphabet dataset contains hand landmark information for static alphabet gestures.

The hand landmarks are extracted using MediaPipe and stored as numerical features for machine learning.

Training and testing data are maintained separately for model development and evaluation.

### J/Z Dataset

A separate sequence dataset was prepared for dynamic J and Z recognition.

The dataset contains three classes: J, Z and OTHER.

The `collect_jz_sequences.py` script is used to collect movement sequences for training the dynamic recognition model.

---

## Model Training

The project uses different approaches for different gesture types.

- The ISL word recognition component uses an LSTM neural network to learn temporal patterns.
- The static ASL alphabet component uses a machine learning classifier trained on normalised hand landmark features.
- The dynamic J/Z component uses a sequence-based deep learning model to learn movement patterns.

Training and evaluation scripts are included in the project for model development and performance analysis.

The project also includes evaluation outputs such as confusion matrices and classification metric figures.

---

## System Requirements

### Hardware

- Laptop or desktop computer
- Webcam or external camera
- Recommended minimum 8 GB RAM

### Software

- Windows or Linux
- Python 3.10 or newer
- Visual Studio Code
- Web browser
- Internet connection for translation and online speech services

---

## Run the Project Locally

### 1. Clone the repository

```bash
git clone <YOUR_GITHUB_REPOSITORY_URL>
cd ConnectSign
```

### 2. Create a virtual environment

```bash
python -m venv venv311
```

### 3. Activate the environment

For Windows PowerShell:

```powershell
.\venv311\Scripts\Activate.ps1
```

### 4. Install dependencies

```bash
pip install -r requirements.txt
```

### 5. Run the application

```bash
python app.py
```

### 6. Open the application

Open your browser and visit:

```text
http://127.0.0.1:5000
```

Allow webcam access when prompted and start using the recognition features.

To stop the application, return to the terminal and press `Ctrl + C`.

---

## Project Structure

```text
ConnectSign/
│
├── app.py
├── requirements.txt
├── README.md
│
├── dataset/
│   ├── asl/
│   └── isl/
│
├── screenshots/
│   ├── landing.png
│   └── app.png
│
├── templates/
│   └── dashboard_new.html
│
├── static/
│   ├── css/
│   └── js/
│
├── isl_lstm_model.keras
├── labels.npy
│
├── asl_landmark_model.pkl
│
├── jz_sequence_model.keras
├── jz_labels.npy
│
├── collect_sequences.py
├── collect_jz_sequences.py
├── train_lstm_model.py
├── train_jz_model.py
├── train_asl_landmarks.py
├── train_asl_landmarks_v2.py
│
├── check_accuracy.py
├── dataset_analysis.py
├── evaluate_alphabet_model.py
├── generate_results_figures.py
│
├── confusion_matrix.png
├── overall_metrics.png
└── per_class_metrics.png
```

Additional dataset, testing and development files may also be present in the repository.

The trained models are included so that the application can perform recognition without retraining every time it is launched.

---

## Known Limitations

- Recognition is limited to the gestures and vocabulary represented in the training datasets.
- Similar-looking hand gestures may sometimes be confused.
- Lighting, camera angle, background and hand positioning can affect recognition.
- Different users may perform the same gesture differently.
- Dynamic gestures require sufficient movement data for reliable recognition.
- Translation and speech services may require an active internet connection.
- The current system is a prototype and does not support every ISL or ASL sign or full sign language grammar.

---

## Future Scope

- Expand the ISL word vocabulary.
- Improve recognition accuracy across different users and environments.
- Support continuous sentence-level sign language recognition.
- Expand dynamic gesture recognition.
- Improve recognition of both hands and complex gestures.
- Add more sign languages and language combinations.
- Explore offline translation and speech capabilities.

---

## Project Information

**Project:** ConnectSign AI – Turning Gestures into Communication

**Institution:** BMS College of Engineering, Bengaluru

**Department:** Artificial Intelligence & Data Science

**Degree:** Bachelor of Engineering

**Project Guide:** Suman M

**Team Members:**
- Bibhashree Rajbhandari
- Bidisha Rajbanshi
- Jnanakshi U

---

ConnectSign AI aims to make communication more accessible by combining computer vision, machine learning, deep learning and language technologies into one integrated platform.

**Every hand has a voice. Every gesture tells a story.**