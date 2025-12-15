# app.py (updated)
from flask import Flask, render_template, Response, request, redirect, url_for, session, jsonify
# try import YOLO (optional)
try:
    from ultralytics import YOLO
except Exception:
    YOLO = None

import cv2, os, pickle, face_recognition
import numpy as np
import mediapipe as mp
import time
import random
import base64

app = Flask(__name__)
app.secret_key = "objectai_secret_key"

# --- Model (optional) ---
MODEL_PATH = "yolov8n.pt"
if YOLO is not None and os.path.exists(MODEL_PATH):
    model = YOLO(MODEL_PATH)
else:
    model = None

# Folders
UPLOAD_FOLDER = "static/uploads"
DETECTED_FOLDER = "static/detected"
FACE_FOLDER = "static/faces"
for folder in [UPLOAD_FOLDER, DETECTED_FOLDER, FACE_FOLDER]:
    os.makedirs(folder, exist_ok=True)

# ------------------------- BASIC ROUTES ------------------------- #
@app.route('/')
def home():
    return render_template('home.html', username=session.get('username'))

@app.route('/about')
def about():
    return render_template('about.html', username=session.get('username'))

@app.route('/login', methods=['GET', 'POST'])
def login():
    if request.method == 'POST':
        username = request.form.get('username', 'User')
        session['username'] = username
        return redirect(url_for('home'))
    return render_template('login.html', username=session.get('username'))

@app.route('/logout')
def logout():
    session.pop('username', None)
    return redirect(url_for('home'))

@app.route('/signup')
def signup():
    return render_template('signup.html', username=session.get('username'))

# ------------------------- IMAGE DETECTOR ------------------------- #
@app.route('/image_detector', methods=['GET', 'POST'])
def image_detector():
    if 'username' not in session:
        return redirect(url_for('login'))
    username = session.get('username')
    detected_image = None

    if request.method == 'POST':
        image = request.files.get('image')
        if image:
            upload_path = os.path.join(UPLOAD_FOLDER, image.filename)
            image.save(upload_path)

            if model:
                results = model(upload_path)
                detected_path = os.path.join(DETECTED_FOLDER, 'detected_' + image.filename)
                for r in results:
                    annotated = r.plot()
                    cv2.imwrite(detected_path, annotated)
                detected_image = detected_path
            else:
                detected_image = upload_path

    return render_template('image_detector.html', detected_image=detected_image, username=username)

# ------------------------- FACE REGISTER (BASE64 from form) ------------------------- #
@app.route('/register_face', methods=['GET', 'POST'])
def register_face():
    """
    Accepts name, age and image_data (base64) from register_face.html.
    Saves image to static/faces and stores encoding + name + age in face_data.pkl.
    """
    if request.method == 'POST':
        name = request.form.get('name', '').strip()
        age = request.form.get('age', '').strip()
        img_data = request.form.get('image_data', '')

        if not name or not age:
            return render_template("register_face.html",
                                   error="Name and age are required.",
                                   username=session.get('username'))

        if not img_data:
            return render_template("register_face.html",
                                   error="Face not captured! Please capture your face.",
                                   username=session.get('username'))

        # decode base64 image
        try:
            if "," in img_data:
                header, encoded = img_data.split(",", 1)
            else:
                encoded = img_data
            img_bytes = base64.b64decode(encoded)
            np_arr = np.frombuffer(img_bytes, np.uint8)
            frame = cv2.imdecode(np_arr, cv2.IMREAD_COLOR)
            if frame is None:
                raise ValueError("Decoded image is None")
        except Exception as e:
            return render_template("register_face.html",
                                   error=f"Image decode error: {e}",
                                   username=session.get('username'))

        # save image
        safe_name = "".join(c for c in name if c.isalnum() or c in (" ", "_", "-")).replace(" ", "_")
        img_path = os.path.join(FACE_FOLDER, f"{safe_name}_{age}.jpg")
        cv2.imwrite(img_path, frame)

        # compute face encoding
        try:
            rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
            encs = face_recognition.face_encodings(rgb)
            if not encs:
                return render_template("register_face.html",
                                       error="No face detected. Try again with better lighting and hold your face clearly.",
                                       username=session.get('username'))
            encoding = encs[0]
        except Exception as e:
            return render_template("register_face.html",
                                   error=f"Face encoding error: {e}",
                                   username=session.get('username'))

        # load existing face_data
        face_data = []
        if os.path.exists("face_data.pkl"):
            try:
                with open("face_data.pkl", "rb") as f:
                    face_data = pickle.load(f)
            except Exception:
                face_data = []

        # append and save
        face_data.append({
            "name": name,
            "age": age,
            "encoding": encoding.tolist()
        })
        with open("face_data.pkl", "wb") as f:
            pickle.dump(face_data, f)

        return render_template("register_face.html",
                               success=True, name=name, age=age,
                               username=session.get('username'))

    return render_template('register_face.html', username=session.get('username'))

# ------------------------- HAND + GESTURE SYSTEM (kept as-is) ------------------------- #
mp_hands = mp.solutions.hands
mp_drawing = mp.solutions.drawing_utils

# Shared state
last_gesture = {"gesture": 0, "timestamp": time.time()}
last_finger = {"x": -1, "y": -1, "timestamp": time.time()}

def count_fingers_strict(hand_landmarks):
    lm = hand_landmarks.landmark
    fingers = 0
    if lm[8].y < lm[6].y: fingers += 1
    if lm[12].y < lm[10].y: fingers += 1
    if lm[16].y < lm[14].y: fingers += 1
    if lm[20].y < lm[18].y: fingers += 1
    return fingers

def gesture_camera_stream():
    global last_gesture, last_finger
    cam = cv2.VideoCapture(0)
    width, height = 320, 240
    cam.set(cv2.CAP_PROP_FRAME_WIDTH, width)
    cam.set(cv2.CAP_PROP_FRAME_HEIGHT, height)

    hands = mp_hands.Hands(max_num_hands=1, min_detection_confidence=0.6, min_tracking_confidence=0.5)

    try:
        while True:
            ret, frame = cam.read()
            if not ret:
                break

            frame = cv2.flip(frame, 1)
            rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
            result = hands.process(rgb)

            gesture_val = 0
            finger_local = {"x": -1, "y": -1}

            if result.multi_hand_landmarks:
                hand = result.multi_hand_landmarks[0]
                f = count_fingers_strict(hand)

                if f == 1:
                    gesture_val = 1
                elif f == 2:
                    gesture_val = 2
                elif f == 3:
                    gesture_val = 3
                elif f == 4:
                    gesture_val = 4
                else:
                    gesture_val = 0

                lm8 = hand.landmark[8]
                x_px = int(lm8.x * width)
                y_px = int(lm8.y * height)
                finger_local = {"x": x_px, "y": y_px}
                cv2.circle(frame, (x_px, y_px), 6, (0, 255, 0), -1)

                mp_drawing.draw_landmarks(frame, hand, mp_hands.HAND_CONNECTIONS,
                                          mp_drawing.DrawingSpec(color=(0, 255, 0), thickness=1, circle_radius=2),
                                          mp_drawing.DrawingSpec(color=(80, 80, 80), thickness=1))
                cv2.putText(frame, f"Gesture: {gesture_val}", (8, 20), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0,255,0), 2)
            else:
                gesture_val = 0
                cv2.putText(frame, "No Hand", (8, 20), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (180,180,180), 1)

            last_gesture["gesture"] = gesture_val
            last_gesture["timestamp"] = time.time()
            last_finger["x"] = finger_local["x"]
            last_finger["y"] = finger_local["y"]
            last_finger["timestamp"] = time.time()

            ok, buf = cv2.imencode(".jpg", frame)
            if not ok:
                continue
            yield (b"--frame\r\nContent-Type: image/jpeg\r\n\r\n" + buf.tobytes() + b"\r\n")
    finally:
        cam.release()
        hands.close()

@app.route("/snake_feed")
def snake_feed():
    if 'username' not in session:
        return redirect(url_for('login'))
    return Response(gesture_camera_stream(), mimetype="multipart/x-mixed-replace; boundary=frame")

@app.route('/feedback')
def feedback():
    return render_template('feedback.html')

@app.route("/gesture")
def gesture():
    return jsonify(last_gesture)

@app.route("/finger")
def finger():
    return jsonify(last_finger)

@app.route("/snake")
def snake():
    if 'username' not in session:
        return redirect(url_for('login'))
    return render_template("snake.html", username=session.get('username'))

# ------------------------- LIVE DETECTION (uses face_data.pkl) ------------------------- #
def gen_frames_live():
    cam = cv2.VideoCapture(0)

    # load registered faces
    face_data = []
    if os.path.exists("face_data.pkl"):
        try:
            with open("face_data.pkl", "rb") as f:
                face_data = pickle.load(f)
        except Exception:
            face_data = []

    known_encodings = []
    known_info = []  # (name, age)
    for entry in face_data:
        try:
            enc = np.array(entry.get("encoding", []), dtype=float)
            if enc.size:
                known_encodings.append(enc)
                known_info.append((entry.get("name", "Unknown"), entry.get("age", "")))
        except Exception:
            continue

    try:
        while True:
            success, frame = cam.read()
            if not success:
                break

            frame = cv2.convertScaleAbs(frame)
            rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)

            # detect faces
            try:
                face_locations = face_recognition.face_locations(rgb)
                face_encodings = face_recognition.face_encodings(rgb, face_locations)
            except Exception:
                face_locations = []
                face_encodings = []

            detected_infos = []  # (top,right,bottom,left,name,age)

            for (top, right, bottom, left), face_encoding in zip(face_locations, face_encodings):
                name = "Person"
                age = ""
                if known_encodings:
                    dists = face_recognition.face_distance(known_encodings, face_encoding)
                    if len(dists) > 0:
                        best_idx = int(np.argmin(dists))
                        # confirm match with tolerance
                        matches = face_recognition.compare_faces(known_encodings, face_encoding, tolerance=0.45)
                        if matches and matches[best_idx]:
                            name, age = known_info[best_idx]
                        else:
                            name = "Unknown"
                    else:
                        name = "Unknown"
                else:
                    name = "Person"

                # draw box + text
                cv2.rectangle(frame, (left, top), (right, bottom), (0, 255, 0), 2)
                text = f"{name}{(' - ' + str(age)) if age else ''}"
                cv2.putText(frame, text, (left, top - 10 if top - 10 > 10 else top + 20),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255,255,255), 2)
                detected_infos.append((top, right, bottom, left, name, age))

            # If YOLO model present, annotate, otherwise keep frame.
            if model:
                try:
                    results = model(frame)
                    annotated = results[0].plot()
                    out_frame = annotated
                except Exception:
                    out_frame = frame
            else:
                out_frame = frame

            # redraw names on out_frame (ensure visibility)
            for (top, right, bottom, left, name, age) in detected_infos:
                text = f"{name}{(' - ' + str(age)) if age else ''}"
                y = max(12, top - 10)
                cv2.putText(out_frame, text, (left, y), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255,255,255), 2)

            _, buffer = cv2.imencode('.jpg', out_frame)
            yield (b"--frame\r\nContent-Type: image/jpeg\r\n\r\n" + buffer.tobytes() + b"\r\n")
    finally:
        cam.release()

@app.route('/video_feed')
def video_feed():
    if 'username' not in session:
        return redirect(url_for('login'))
    return Response(gen_frames_live(), mimetype='multipart/x-mixed-replace; boundary=frame')

@app.route('/live_detection')
def live_detection():
    if 'username' not in session:
        return redirect(url_for('login'))
    return render_template('live_detection.html', username=session.get('username'))

@app.route('/contact', methods=['GET', 'POST'])
def contact():
    if request.method == 'POST':
        name = request.form.get("name")
        email = request.form.get("email")
        message = request.form.get("message")

        print("New message received:")
        print(name, email, message)

        return render_template("contact.html", success=True)

    return render_template("contact.html")

# ------------------------- RUN ------------------------- #
if __name__ == "__main__":
    # run on all interfaces; change host to '127.0.0.1' if you prefer local-only
    app.run(host='0.0.0.0', debug=True)
