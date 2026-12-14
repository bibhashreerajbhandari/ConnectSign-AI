
import os
import re
import html
import cv2
import json
import time
import joblib
import threading
import tempfile
import numpy as np
import mediapipe as mp
import tensorflow as tf

from collections import deque
from functools import lru_cache
from urllib.parse import urlencode
from urllib.request import Request, urlopen

from flask import (
    Flask, render_template, Response,
    jsonify, request, send_file
)
from flask_cors import CORS
from gtts import gTTS


# =========================================
# FLASK
# =========================================

app = Flask(__name__)
CORS(app)


# =========================================
# LANGUAGES
# =========================================

LANG_CODES = {
    "English": "en",
    "Hindi": "hi",
    "Marathi": "mr",
    "Bengali": "bn",
    "Tamil": "ta",
    "Malayalam": "ml",
    "Gujarati": "gu",
    "Urdu": "ur",
    "Punjabi": "pa",
    "Nepali": "ne",
    "Spanish": "es",
    "French": "fr",
    "German": "de",
    "Arabic": "ar",
    "Chinese": "zh-CN",
    "Japanese": "ja",
    "Korean": "ko",
    "Thai": "th",
    "Russian": "ru",
    "Portuguese": "pt"
}

LANGUAGES = list(LANG_CODES.keys())


# =========================================
# LOAD MODELS
# =========================================

print("Loading ISL word model...")

word_model = tf.keras.models.load_model(
    "isl_lstm_model.keras"
)

word_labels = np.load(
    "labels.npy",
    allow_pickle=True
)

print("ISL word model loaded.")

print("Loading ASL alphabet model...")

asl_model = joblib.load(
    "asl_landmark_model.pkl"
)

asl_labels = asl_model.classes_

print("ASL alphabet model loaded.")


# Optional dynamic J/Z model

jz_model = None
jz_labels = []

if (
    os.path.exists("jz_sequence_model.keras")
    and os.path.exists("jz_labels.npy")
):
    try:
        jz_model = tf.keras.models.load_model(
            "jz_sequence_model.keras"
        )

        jz_labels = np.load(
            "jz_labels.npy",
            allow_pickle=True
        )

        print("Dynamic J/Z model loaded.")

    except Exception as error:
        print("J/Z model could not load:", error)


# =========================================
# SETTINGS
# =========================================

HOLD_FRAMES = 3

WORD_CONF_THRESHOLD = 0.40

ASL_CONF_THRESHOLD = 0.45

ASL_STABLE_FRAMES = 4

CANDIDATE_STABLE_SECONDS = 1.0

JZ_CONF_THRESHOLD = 0.60

JZ_SEQUENCE_LENGTH = 30

JZ_PREDICT_EVERY = 3


# =========================================
# GLOBAL STATE
# =========================================

cap = None

camera_lock = threading.RLock()

state_lock = threading.RLock()

camera_running = False

recognition_mode = "word"

sentence_items = []

current_sign = None

confidence = 0.0

current_type = None

pending_word = None

pending_type = None

hold_counter = 0

hold_progress = 0

sequence = deque(maxlen=20)

word_prediction_history = deque(maxlen=4)

word_prediction_queue = deque(maxlen=4)

asl_prediction_history = deque(
    maxlen=ASL_STABLE_FRAMES
)

jz_sequence = deque(
    maxlen=JZ_SEQUENCE_LENGTH
)

jz_prediction_history = deque(maxlen=5)

jz_frame_counter = 0

candidate_list = []

stable_best_letter = None

stable_best_since = None


# =========================================
# MEDIAPIPE
# =========================================

mp_hands = mp.solutions.hands

hands = mp_hands.Hands(
    static_image_mode=False,
    max_num_hands=2,
    model_complexity=0,
    min_detection_confidence=0.6,
    min_tracking_confidence=0.6
)


# =========================================
# LANDMARK EXTRACTION
# =========================================

def extract_landmarks(results):

    left = [0] * 63
    right = [0] * 63

    if results.multi_hand_landmarks and results.multi_handedness:

        for idx, hand_landmarks in enumerate(
            results.multi_hand_landmarks
        ):

            hand_label = (
                results.multi_handedness[idx]
                .classification[0]
                .label
            )

            coords = []

            for lm in hand_landmarks.landmark:

                coords.extend([
                    lm.x,
                    lm.y,
                    lm.z
                ])

            if hand_label == "Left":
                left = coords
            else:
                right = coords

    points = np.array(
        left + right,
        dtype=np.float32
    ).reshape(42, 3)

    points = points - points[0]

    scale = np.linalg.norm(
        points[12][:2]
    )

    if scale == 0:
        scale = 1

    points = points / scale

    return points.reshape(-1)


def extract_asl_landmarks(results):

    if not results.multi_hand_landmarks:
        return None

    hand = results.multi_hand_landmarks[0]

    points = np.array(
        [
            [lm.x, lm.y, lm.z]
            for lm in hand.landmark
        ],
        dtype=np.float32
    )

    points = points - points[0]

    scale = np.max(
        np.abs(points[:, :2])
    )

    if scale < 1e-6:
        return None

    points = points / scale

    return points.flatten().reshape(1, -1)


def extract_jz_landmarks(results):

    if not results.multi_hand_landmarks:
        return None

    hand = results.multi_hand_landmarks[0]

    points = np.array(
        [
            [lm.x, lm.y, lm.z]
            for lm in hand.landmark
        ],
        dtype=np.float32
    )

    points = points - points[0]

    scale = np.max(
        np.abs(points[:, :2])
    )

    if scale < 1e-6:
        return None

    points = points / scale

    return points.flatten()


# =========================================
# SENTENCE HELPERS
# =========================================

def get_sentence():

    parts = []
    letter_buffer = ""

    for item in sentence_items:

        if item["type"] == "letter":

            letter_buffer += item["text"]

        else:

            if letter_buffer:
                parts.append(letter_buffer)
                letter_buffer = ""

            parts.append(item["text"])

    if letter_buffer:
        parts.append(letter_buffer)

    return " ".join(parts)


def get_sentence_display_items():

    display = []
    letter_buffer = ""

    for item in sentence_items:

        if item["type"] == "letter":

            letter_buffer += item["text"]

        else:

            if letter_buffer:
                display.append(letter_buffer)
                letter_buffer = ""

            display.append(item["text"])

    if letter_buffer:
        display.append(letter_buffer)

    return display


# =========================================
# RESET RECOGNITION
# =========================================

def reset_recognition():

    global current_sign, confidence, current_type
    global pending_word, pending_type
    global hold_counter, hold_progress
    global candidate_list
    global stable_best_letter, stable_best_since
    global jz_frame_counter

    with state_lock:

        current_sign = None
        confidence = 0.0
        current_type = None

        pending_word = None
        pending_type = None

        hold_counter = 0
        hold_progress = 0

        candidate_list = []

        stable_best_letter = None
        stable_best_since = None

        sequence.clear()
        word_prediction_history.clear()
        word_prediction_queue.clear()

        asl_prediction_history.clear()

        jz_sequence.clear()
        jz_prediction_history.clear()

        jz_frame_counter = 0


# =========================================
# CANDIDATE GENERATION
# =========================================

def get_letter_candidates(asl_features, jz_probabilities=None):

    probabilities = asl_model.predict_proba(
        asl_features
    )[0]

    scores = {}

    top_indices = np.argsort(
        probabilities
    )[::-1][:3]

    for idx in top_indices:

        letter = str(
            asl_labels[idx]
        ).upper()

        scores[letter] = float(
            probabilities[idx]
        )

    # Add dynamic J/Z predictions if available

    if (
        jz_probabilities is not None
        and jz_model is not None
    ):

        for idx, score in enumerate(jz_probabilities):

            label = str(
                jz_labels[idx]
            ).upper()

            if label in ("J", "Z"):

                score = float(score)

                if score >= JZ_CONF_THRESHOLD:

                    scores[label] = max(
                        scores.get(label, 0.0),
                        score
                    )

    # Keep J as an alternative when I is the best match

    best_letter = max(
        scores,
        key=scores.get
    )

    if best_letter == "I":

        scores["J"] = max(
            scores.get("J", 0.0),
            scores["I"] * 0.90
        )

    # Keep Z as an alternative when L is the best match

    elif best_letter == "L":

        scores["Z"] = max(
            scores.get("Z", 0.0),
            scores["L"] * 0.90
        )

    sorted_candidates = sorted(
        scores.items(),
        key=lambda item: item[1],
        reverse=True
    )

    return [
        {
            "letter": letter,
            "confidence": round(score * 100, 2)
        }
        for letter, score in sorted_candidates[:3]
    ]


def update_candidate_suggestions(new_candidates):

    global candidate_list
    global stable_best_letter
    global stable_best_since

    if not new_candidates:
        return

    now = time.time()

    current_top_letters = {
        item["letter"] for item in new_candidates
    }

    best_letter = new_candidates[0]["letter"]

    # Do not restart the stability timer for small prediction changes.
    # If the previous best letter is still among the top suggestions,
    # treat the prediction as stable instead of flickering between labels.

    if (
        stable_best_letter is not None
        and stable_best_letter in current_top_letters
    ):
        best_letter = stable_best_letter

    elif best_letter != stable_best_letter:

        stable_best_letter = best_letter
        stable_best_since = now

        return

    if stable_best_since is None:

        stable_best_letter = best_letter
        stable_best_since = now

        return

    if now - stable_best_since >= CANDIDATE_STABLE_SECONDS:

        # Keep the stable candidate first, followed by the next best options.

        ordered_candidates = sorted(
            new_candidates,
            key=lambda item: (
                item["letter"] != stable_best_letter,
                -item["confidence"]
            )
        )

        candidate_list = ordered_candidates[:3]


# =========================================
# CAMERA STREAM
# =========================================

def generate_frames():

    global cap, camera_running
    global current_sign, confidence, current_type
    global pending_word, pending_type
    global hold_counter, hold_progress
    global jz_frame_counter

    with camera_lock:

        if cap is not None:
            cap.release()

        cap = cv2.VideoCapture(0)

        cap.set(cv2.CAP_PROP_FRAME_WIDTH, 480)
        cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 360)
        cap.set(cv2.CAP_PROP_FPS, 30)
        cap.set(cv2.CAP_PROP_BUFFERSIZE, 1)

        local_cap = cap

    if not local_cap.isOpened():

        with state_lock:
            camera_running = False

        with camera_lock:

            if cap is local_cap:
                local_cap.release()
                cap = None

        return

    with state_lock:
        camera_running = True

    frame_counter = 0

    try:

        while True:

            with state_lock:

                running = camera_running
                active_mode = recognition_mode

            if not running:
                break

            success, frame = local_cap.read()

            if not success:
                break

            frame = cv2.flip(frame, 1)

            rgb = cv2.cvtColor(
                frame,
                cv2.COLOR_BGR2RGB
            )

            results = hands.process(rgb)

            frame_counter += 1

            selected_label = None
            selected_conf = 0.0
            word_prediction_made = False

            # =================================
            # WORD MODE
            # =================================

            if active_mode == "word":

                landmarks = extract_landmarks(results)

                # Keep the original every-second-frame sampling used
                # by the trained 20-frame sequence model.
                if frame_counter % 2 == 0:

                    sequence.append(landmarks)

                    if len(sequence) == 20:

                        input_data = np.expand_dims(
                            np.array(
                                sequence,
                                dtype=np.float32
                            ),
                            axis=0
                        )

                        prediction = word_model.predict(
                            input_data,
                            verbose=0
                        )[0]

                        word_prediction_history.append(
                            prediction
                        )

                        avg_pred = np.mean(
                            word_prediction_history,
                            axis=0
                        )

                        idx = int(
                            np.argmax(avg_pred)
                        )

                        selected_conf = float(
                            avg_pred[idx]
                        )

                        candidate = str(
                            word_labels[idx]
                        ).strip()

                        word_prediction_queue.append(
                            candidate
                        )

                        if len(word_prediction_queue) == 4:

                            candidate = max(
                                set(word_prediction_queue),
                                key=word_prediction_queue.count
                            )

                        word_prediction_made = True

                        if (
                            selected_conf >= WORD_CONF_THRESHOLD
                            and candidate.upper() != "NO_SIGN"
                        ):

                            selected_label = candidate

                asl_prediction_history.clear()
                jz_sequence.clear()
                jz_prediction_history.clear()

            # =================================
            # LETTER MODE
            # =================================

            else:

                asl_features = extract_asl_landmarks(
                    results
                )

                jz_features = extract_jz_landmarks(
                    results
                )

                jz_probabilities = None

                if asl_features is not None:

                    probabilities = asl_model.predict_proba(
                        asl_features
                    )[0]

                    idx = int(
                        np.argmax(probabilities)
                    )

                    static_letter = str(
                        asl_labels[idx]
                    ).upper()

                    static_conf = float(
                        probabilities[idx]
                    )

                    asl_prediction_history.append(
                        static_letter
                    )

                    if (
                        static_conf >= ASL_CONF_THRESHOLD
                        and len(asl_prediction_history) >= ASL_STABLE_FRAMES
                    ):

                        stable_letter = max(
                            set(asl_prediction_history),
                            key=asl_prediction_history.count
                        )

                        if (
                            asl_prediction_history.count(stable_letter)
                            >= ASL_STABLE_FRAMES
                        ):

                            selected_label = stable_letter
                            selected_conf = static_conf

                else:

                    asl_prediction_history.clear()

                # Dynamic J/Z model

                if (
                    jz_model is not None
                    and jz_features is not None
                ):

                    jz_frame_counter += 1

                    if jz_frame_counter % JZ_PREDICT_EVERY == 0:

                        jz_sequence.append(jz_features)

                    if len(jz_sequence) == JZ_SEQUENCE_LENGTH:

                        jz_input = np.expand_dims(
                            np.array(
                                jz_sequence,
                                dtype=np.float32
                            ),
                            axis=0
                        )

                        jz_prediction = jz_model.predict(
                            jz_input,
                            verbose=0
                        )[0]

                        jz_probabilities = jz_prediction

                        jz_idx = int(
                            np.argmax(jz_prediction)
                        )

                        jz_label = str(
                            jz_labels[jz_idx]
                        ).upper()

                        jz_conf = float(
                            jz_prediction[jz_idx]
                        )

                        jz_prediction_history.append(
                            jz_label
                        )

                        if (
                            jz_label in ("J", "Z")
                            and jz_conf >= JZ_CONF_THRESHOLD
                            and len(jz_prediction_history) >= 3
                        ):

                            stable_jz = max(
                                set(jz_prediction_history),
                                key=jz_prediction_history.count
                            )

                            if (
                                stable_jz in ("J", "Z")
                                and jz_prediction_history.count(stable_jz) >= 3
                            ):

                                selected_label = stable_jz
                                selected_conf = jz_conf

                else:

                    jz_sequence.clear()
                    jz_prediction_history.clear()

                # Update suggestions

                if asl_features is not None:

                    new_candidates = get_letter_candidates(
                        asl_features,
                        jz_probabilities
                    )

                    update_candidate_suggestions(
                        new_candidates
                    )

                sequence.clear()
                word_prediction_history.clear()
                word_prediction_queue.clear()

            # =================================
            # UPDATE STATE
            # =================================

            with state_lock:

                if active_mode == "letter":

                    if selected_label is not None:

                        current_sign = selected_label

                        confidence = round(
                            selected_conf * 100,
                            2
                        )

                        current_type = "letter"

                    else:

                        current_sign = None
                        confidence = 0.0
                        current_type = None

                else:

                    # The word model only makes a new prediction every
                    # second camera frame. Do not clear its detection or
                    # reset the hold counter on the frames between predictions.
                    if word_prediction_made:

                        if selected_label is not None:

                            current_sign = selected_label

                            confidence = round(
                                selected_conf * 100,
                                2
                            )

                            current_type = "word"

                            if pending_word is None:

                                hold_counter += 1

                                hold_progress = min(
                                    100,
                                    int(
                                        (hold_counter / HOLD_FRAMES) * 100
                                    )
                                )

                                if hold_counter >= HOLD_FRAMES:

                                    pending_word = selected_label
                                    pending_type = "word"

                        else:

                            current_sign = None
                            confidence = 0.0
                            current_type = None

                            if pending_word is None:

                                hold_counter = 0
                                hold_progress = 0

                label_to_draw = current_sign
                type_to_draw = current_type

            if label_to_draw:

                cv2.putText(
                    frame,
                    f"{type_to_draw.upper()}: {label_to_draw}",
                    (20, 40),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.9,
                    (185, 168, 232),
                    2
                )

            ret, buffer = cv2.imencode(
                ".jpg",
                frame,
                [int(cv2.IMWRITE_JPEG_QUALITY), 75]
            )

            if not ret:
                continue

            yield (
                b"--frame\r\n"
                b"Content-Type: image/jpeg\r\n\r\n"
                + buffer.tobytes()
                + b"\r\n"
            )

    finally:

        with camera_lock:

            if cap is local_cap:
                local_cap.release()
                cap = None

        with state_lock:
            camera_running = False


# =========================================
# CAMERA ROUTES
# =========================================

@app.route("/video_feed")
def video_feed():

    return Response(
        generate_frames(),
        mimetype="multipart/x-mixed-replace; boundary=frame"
    )


@app.route("/api/stop_camera", methods=["POST"])
def stop_camera():

    global cap, camera_running

    with state_lock:
        camera_running = False

    with camera_lock:

        if cap is not None:
            cap.release()
            cap = None

    reset_recognition()

    return jsonify({
        "status": "stopped"
    })


# =========================================
# MODE ROUTE
# =========================================

@app.route("/api/set_mode", methods=["POST"])
def set_mode():

    global recognition_mode

    data = request.get_json(silent=True) or {}

    new_mode = str(
        data.get("mode", "")
    ).strip().lower()

    if new_mode not in ("word", "letter"):

        return jsonify({
            "error": "Mode must be 'word' or 'letter'."
        }), 400

    with state_lock:
        recognition_mode = new_mode

    reset_recognition()

    return jsonify({
        "status": "ok",
        "mode": recognition_mode
    })


# =========================================
# STATE ROUTE
# =========================================

@app.route("/api/state")
def get_state():

    with state_lock:

        return jsonify({

            "current_sign": current_sign,

            "confidence": confidence,

            "current_type": current_type,

            "pending_word": pending_word,

            "pending_type": pending_type,

            "hold_progress": hold_progress,

            "sentence_words": get_sentence_display_items(),

            "sentence": get_sentence(),

            "camera_running": camera_running,

            "mode": recognition_mode,

            "candidates": candidate_list,

            "capture_locked": False

        })


# =========================================
# SELECT LETTER CANDIDATE
# =========================================

@app.route("/api/select_candidate", methods=["POST"])
def select_candidate():

    data = request.get_json(silent=True) or {}

    selected_letter = str(
        data.get("letter", "")
    ).strip().upper()

    if not selected_letter:

        return jsonify({
            "error": "No letter selected."
        }), 400

    with state_lock:

        if recognition_mode != "letter":

            return jsonify({
                "error": "Switch to Letter Mode first."
            }), 400

        allowed_letters = {
            item["letter"]
            for item in candidate_list
        }

        if selected_letter not in allowed_letters:

            return jsonify({
                "error": "That suggestion is not available."
            }), 400

        sentence_items.append({
            "text": selected_letter,
            "type": "letter"
        })

        return jsonify({

            "status": "ok",

            "selected": selected_letter,

            "sentence": get_sentence(),

            "sentence_words": get_sentence_display_items(),

            "capture_locked": False

        })


# =========================================
# SENTENCE ROUTES
# =========================================

@app.route("/api/confirm_word", methods=["POST"])
def confirm_word():

    global pending_word, pending_type
    global hold_counter, hold_progress

    with state_lock:

        if pending_word:

            sentence_items.append({
                "text": str(pending_word),
                "type": pending_type or "word"
            })

        pending_word = None
        pending_type = None

        hold_counter = 0
        hold_progress = 0

    return jsonify({
        "status": "ok",
        "sentence": get_sentence()
    })


@app.route("/api/skip_word", methods=["POST"])
def skip_word():

    global pending_word, pending_type
    global hold_counter, hold_progress

    with state_lock:

        pending_word = None
        pending_type = None

        hold_counter = 0
        hold_progress = 0

    return jsonify({
        "status": "skipped"
    })


@app.route("/api/clear_sentence", methods=["POST"])
def clear_sentence():

    with state_lock:
        sentence_items.clear()

    return jsonify({
        "status": "cleared"
    })


@app.route("/api/add_custom_text", methods=["POST"])
def add_custom_text():

    data = request.get_json(silent=True) or {}

    custom_text = str(
        data.get("text", "")
    ).strip()

    if custom_text:

        with state_lock:

            sentence_items.append({
                "text": custom_text,
                "type": "word"
            })

    return jsonify({
        "status": "ok"
    })


@app.route("/api/remove_last_word", methods=["POST"])
def remove_last_word():

    with state_lock:

        if sentence_items:
            sentence_items.pop()

    return jsonify({
        "status": "removed"
    })


# =========================================
# TEXT CLEANING
# =========================================

def clean_text_for_speech(text):

    text = str(text)

    # Remove unwanted HTML/XML tags returned by translation.

    text = re.sub(
        r"<[^>]*>",
        " ",
        text
    )

    # Decode HTML entities.

    text = html.unescape(text)

    # Convert model labels into readable words.

    text = text.replace("_", " ")

    return " ".join(text.split())


# =========================================
# TRANSLATION
# =========================================

last_translation_time = 0

translation_lock = threading.Lock()


def translate_chunk_mymemory(text, target_code):

    global last_translation_time

    params = urlencode({

        "q": text,

        "langpair": f"en|{target_code}",

        "mt": "1"

    })

    url = (
        "https://api.mymemory.translated.net/get?"
        + params
    )

    with translation_lock:

        wait_time = 1.2 - (
            time.time() - last_translation_time
        )

        if wait_time > 0:
            time.sleep(wait_time)

        req = Request(
            url,
            headers={
                "User-Agent": "ConnectSignAI/1.0"
            }
        )

        with urlopen(req, timeout=20) as response:

            result = json.loads(
                response.read().decode("utf-8")
            )

        last_translation_time = time.time()

    if result.get("quotaFinished"):

        raise Exception(
            "MyMemory daily translation quota reached."
        )

    if result.get("responseStatus") != 200:

        raise Exception(
            result.get(
                "responseDetails",
                "Translation failed."
            )
        )

    translated = (
        result.get("responseData", {})
        .get("translatedText")
    )

    if not translated:
        raise Exception("No translation returned.")

    return clean_text_for_speech(translated)


def split_translation_text(text, max_bytes=450):

    words = text.split()

    chunks = []

    current = ""

    for word in words:

        candidate = (
            current + " " + word
        ).strip()

        if (
            len(candidate.encode("utf-8")) > max_bytes
            and current
        ):

            chunks.append(current)
            current = word

        else:

            current = candidate

    if current:
        chunks.append(current)

    return chunks


@lru_cache(maxsize=100)
def cached_translation(sentence, target_code):

    sentence = clean_text_for_speech(sentence)

    chunks = split_translation_text(sentence)

    translated_chunks = [

        translate_chunk_mymemory(
            chunk,
            target_code
        )

        for chunk in chunks

    ]

    translated_text = " ".join(
        translated_chunks
    )

    return clean_text_for_speech(translated_text)


# =========================================
# TRANSLATE ROUTE
# =========================================

@app.route("/api/translate", methods=["POST"])
def translate():

    data = request.get_json(silent=True) or {}

    sentence = clean_text_for_speech(
        data.get("sentence", "")
    )

    language = data.get(
        "language",
        "English"
    )

    if not sentence:

        return jsonify({
            "translated": ""
        })

    target_code = LANG_CODES.get(language)

    if not target_code:

        return jsonify({
            "error": "Unsupported language."
        }), 400

    if target_code == "en":

        return jsonify({
            "translated": sentence
        })

    try:

        translated = cached_translation(
            sentence,
            target_code
        )

        return jsonify({
            "translated": translated
        })

    except Exception as error:

        print(
            "TRANSLATION ERROR:",
            repr(error)
        )

        return jsonify({

            "error": (
                "Translation service is temporarily unavailable. "
                "Please try again later."
            )

        }), 503


# =========================================
# SPEECH ROUTE
# =========================================

@app.route("/api/speak", methods=["POST"])
def speak():

    data = request.get_json(silent=True) or {}

    sentence = clean_text_for_speech(

        data.get("sentence")
        or data.get("text")
        or data.get("currentSentence")
        or ""

    )

    language = data.get(
        "language",
        "English"
    )

    lang_code = LANG_CODES.get(
        language,
        "en"
    )

    if not sentence:

        return jsonify({
            "error": "No sentence received"
        }), 400

    try:

        if lang_code == "en":

            speech_text = sentence

        else:

            speech_text = cached_translation(
                sentence,
                lang_code
            )

        speech_text = clean_text_for_speech(
            speech_text
        )

        tts = gTTS(
            text=speech_text,
            lang=lang_code,
            slow=False
        )

        temp_file = tempfile.NamedTemporaryFile(
            delete=False,
            suffix=".mp3"
        )

        temp_path = temp_file.name

        temp_file.close()

        tts.save(temp_path)

        return send_file(
            temp_path,
            mimetype="audio/mpeg",
            as_attachment=False
        )

    except Exception as error:

        print(
            "SPEECH ERROR:",
            repr(error)
        )

        return jsonify({
            "error": "Speech generation failed."
        }), 503


# =========================================
# DASHBOARD AND ALL LETTERS PAGES
# =========================================

@app.route("/")
@app.route("/dashboard")
def dashboard():

    return render_template(
        "dashboard_new.html",
        languages=LANGUAGES
    )


@app.route("/alphabet")
def alphabet():

    return render_template(
        "alphabet.html"
    )


# =========================================
# RUN
# =========================================

if __name__ == "__main__":

    app.run(
        debug=False,
        use_reloader=False
    )
