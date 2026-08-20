import sys
import os
import cv2
import sqlite3
import numpy as np
import face_recognition
import time
from PyQt6.QtWidgets import (
    QApplication, QWidget, QLineEdit, QPushButton,
    QVBoxLayout, QFileDialog, QMessageBox, QLabel
)
from PyQt6.QtGui import QIcon, QImage, QPixmap
from PyQt6.QtCore import QThread, pyqtSignal

DB_NAME = "users.db"
FACE_DIR = "training_faces"

class TrainThread(QThread):
    completed = pyqtSignal(int)
    error = pyqtSignal(str)

    def __init__(self, first_name, last_name, age, job, file_path,
                 cursor, conn, face_cascade, face_dir, trainer_file):
        super().__init__()
        self.first_name = first_name
        self.last_name = last_name
        self.age = age
        self.job = job
        self.file_path = file_path
        self.cursor = cursor
        self.conn = conn
        self.face_cascade = face_cascade
        self.face_dir = face_dir
        self.trainer_file = trainer_file

    def run(self):
        try:
            print(f"Loaded image path: {self.file_path}")
            img = cv2.imread(self.file_path)
            if img is None:
                self.error.emit("Photo could not be loaded!")
                return

            gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)

            if self.face_cascade.empty():
                self.error.emit("Error: Haar cascade file not loaded!")
                return

            faces_detected = self.face_cascade.detectMultiScale(gray, scaleFactor=1.05, minNeighbors=3)
            if len(faces_detected) == 0:
                self.error.emit("No face found in the photo!")
                return

            self.cursor.execute(
                "INSERT INTO users (first_name, last_name, age, job) VALUES (?, ?, ?, ?)",
                (self.first_name, self.last_name, self.age, self.job),
            )
            self.conn.commit()
            user_id = self.cursor.lastrowid

            (x, y, w, h) = faces_detected[0]
            face_roi = gray[y:y+h, x:x+w]
            face_file = os.path.join(self.face_dir, f"user.{user_id}.1.jpg")
            cv2.imwrite(face_file, face_roi)

            files = [f for f in os.listdir(self.face_dir) if f.endswith(".jpg")]
            if len(files) == 0:
                self.error.emit("Not enough face data for training!")
                return

            recognizer = cv2.face.LBPHFaceRecognizer_create()
            if recognizer is None:
                self.error.emit("LBPHFaceRecognizer could not be created!")
                return

            faces = []
            ids = []
            for file in files:
                path = os.path.join(self.face_dir, file)
                img_gray = cv2.imread(path, cv2.IMREAD_GRAYSCALE)
                id = int(file.split(".")[1])
                faces.append(img_gray)
                ids.append(id)

            if len(faces) > 0:
                recognizer.train(faces, np.array(ids))
                recognizer.save(self.trainer_file)
                print("Training completed successfully!")

            self.completed.emit(user_id)

        except Exception as e:
            self.error.emit(str(e))


class FaceRecognitionApp(QWidget):
    def __init__(self):
        super().__init__()
        self.setWindowTitle("Face Recognition Application")
        self.setGeometry(100, 100, 400, 300)
        self.setWindowIcon(QIcon("icon.ico"))

        if not os.path.exists(FACE_DIR):
            os.makedirs(FACE_DIR)

        self.first_name_input = QLineEdit()
        self.first_name_input.setPlaceholderText("Enter your first name")

        self.last_name_input = QLineEdit()
        self.last_name_input.setPlaceholderText("Enter your last name")

        self.age_input = QLineEdit()
        self.age_input.setPlaceholderText("Enter your age")

        self.job_input = QLineEdit()
        self.job_input.setPlaceholderText("Enter your job")

        self.save_button = QPushButton("Save User and Train")
        self.save_button.clicked.connect(self.save_and_train)

        self.recognize_button = QPushButton("Recognize Face")
        self.recognize_button.clicked.connect(self.recognize_face)

        self.security_button = QPushButton("Start Security System")
        self.security_button.clicked.connect(self.start_security_system)

        layout = QVBoxLayout()
        layout.addWidget(self.first_name_input)
        layout.addWidget(self.last_name_input)
        layout.addWidget(self.age_input)
        layout.addWidget(self.job_input)
        layout.addWidget(self.save_button)
        layout.addWidget(self.recognize_button)
        layout.addWidget(self.security_button)

        self.setLayout(layout)

        self.conn = sqlite3.connect(DB_NAME)
        self.cursor = self.conn.cursor()
        self.cursor.execute(
            """
            CREATE TABLE IF NOT EXISTS users (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                first_name TEXT,
                last_name TEXT,
                age TEXT,
                job TEXT
            )
            """
        )
        self.conn.commit()

        self.face_cascade = cv2.CascadeClassifier(cv2.data.haarcascades + "haarcascade_frontalface_default.xml")
        self.recognizer = cv2.face.LBPHFaceRecognizer_create()

        self.trainer_file = "trainer.yml"
        self.training_done = False
        if os.path.exists(self.trainer_file):
            self.recognizer.read(self.trainer_file)
            self.training_done = True

        self.result_window = None
        self.train_thread = None

    def save_and_train(self):
        first_name = self.first_name_input.text().strip()
        last_name = self.last_name_input.text().strip()
        age = self.age_input.text().strip()
        job = self.job_input.text().strip()

        if not (first_name and last_name and age and job):
            QMessageBox.warning(self, "Missing Information", "Please fill in all fields!")
            return

        file_path, _ = QFileDialog.getOpenFileName(self, "Select Face Photo", "", "Image Files (*.jpg *.jpeg *.png)")
        if not file_path:
            return

        self.save_button.setEnabled(False)
        self.train_thread = TrainThread(
            first_name, last_name, age, job, file_path,
            self.cursor, self.conn,
            self.face_cascade, FACE_DIR,
            self.trainer_file
        )
        self.train_thread.completed.connect(self.on_training_completed)
        self.train_thread.error.connect(self.on_training_error)
        self.train_thread.finished.connect(lambda: self.save_button.setEnabled(True))
        self.train_thread.start()

    def on_training_completed(self, user_id):
        self.training_done = True
        QMessageBox.information(self, "Success", f"User saved and face trained.\nID: {user_id}")

    def on_training_error(self, message):
        QMessageBox.critical(self, "Error", message)

    def recognize_face(self):
        if not self.training_done:
            QMessageBox.warning(self, "Warning", "You must save a user and train faces first!")
            return

        file_path, _ = QFileDialog.getOpenFileName(self, "Select Photo to Recognize", "", "Image Files (*.jpg *.jpeg *.png)")
        if not file_path:
            return

        img = cv2.imread(file_path)
        if img is None:
            QMessageBox.critical(self, "Error", "Photo could not be loaded!")
            return

        gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
        faces_detected = self.face_cascade.detectMultiScale(gray, scaleFactor=1.1, minNeighbors=5)

        if len(faces_detected) == 0:
            QMessageBox.information(self, "Result", "No face found in the photo!")
            return

        for (x, y, w, h) in faces_detected:
            face_roi = gray[y:y+h, x:x+w]
            id_, confidence = self.recognizer.predict(face_roi)

            if confidence < 70:
                self.cursor.execute("SELECT * FROM users WHERE id=?", (id_,))
                row = self.cursor.fetchone()
                if row:
                    first_name, last_name, age, job = row[1], row[2], row[3], row[4]
                    cv2.rectangle(img, (x, y), (x+w, y+h), (0, 255, 0), 2)
                    cv2.putText(img, f"{first_name} {last_name}", (x, y - 10),
                                cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0,255,0), 2)
                    cv2.putText(img, f"Age: {age}", (x, y + h + 25),
                                cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0,255,0), 2)
                    cv2.putText(img, f"Job: {job}", (x, y + h + 50),
                                cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0,255,0), 2)
                else:
                    cv2.putText(img, "Unknown", (x, y - 10),
                                cv2.FONT_HERSHEY_SIMPLEX,                    cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0,0,255), 2)
            else:
                cv2.putText(img, "Recognition failed", (x, y - 10),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0,0,255), 2)

        img_rgb = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
        h, w, ch = img_rgb.shape
        bytes_per_line = ch * w
        qt_img = QImage(img_rgb.data, w, h, bytes_per_line, QImage.Format.Format_RGB888)

        label = QLabel()
        label.setPixmap(QPixmap.fromImage(qt_img))
        label.setWindowTitle("Face Recognition Result")
        label.resize(w, h)
        label.show()

        self.result_window = label

    def start_security_system(self):
        
        reference_image_path, _ = QFileDialog.getOpenFileName(self, "Select Reference Image", "", "Image Files (*.jpg *.jpeg *.png)")
        if not reference_image_path:
            return

        reference_image = face_recognition.load_image_file(reference_image_path)
        try:
            my_face_encoding = face_recognition.face_encodings(reference_image)[0]
        except IndexError:
            QMessageBox.critical(self, "Error", "No face found in the reference image!")
            return

        camera = cv2.VideoCapture(0)
        last_seen_time = time.time()
        timeout_seconds = 5  # adjust as needed

        QMessageBox.information(self, "Security System", "System started... Watching you!")

        while True:
            ret, frame = camera.read()
            if not ret:
                break

            current_faces = face_recognition.face_encodings(frame)
            face_found = False

            for face in current_faces:
                match = face_recognition.compare_faces([my_face_encoding], face)
                if match[0]:
                    face_found = True
                    last_seen_time = time.time()
                    print("I see you")
                    break

            now = time.time()
            elapsed = now - last_seen_time

            if elapsed > timeout_seconds:
                print("You have been absent for too long. Shutting down the computer!")
                os.system("shutdown /s /t 1")
                break

            remaining = int(timeout_seconds - elapsed)
            cv2.putText(frame, f"Shutdown in: {remaining} sec", (50, 50),
                        cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 0, 255), 2)

            cv2.imshow("Security System", frame)

            if cv2.waitKey(1) & 0xFF == ord('q'):
                break

        camera.release()
        cv2.destroyAllWindows()


if __name__ == "__main__":
    app = QApplication(sys.argv)
    window = FaceRecognitionApp()
    window.show()
    sys.exit(app.exec()) 
