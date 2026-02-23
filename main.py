import cv2
import os
import numpy as np

#Path to memes folder
MEMES_FOLDER = os.path.join(os.path.dirname(__file__), 'memes')

#Load Haar Cascade for face detection (OpenCV built-in)
FACE_CASCADE_PATH = cv2.data.haarcascades + 'haarcascade_frontalface_default.xml'
face_cascade = cv2.CascadeClassifier(FACE_CASCADE_PATH)

#LBPH face recognizer (OpenCV built-in)
lbph = cv2.face.LBPHFaceRecognizer_create()

def load_memes():
    #Load meme images, detect face inside each meme
    #Store meme names + images
    faces = [] #cropped meme faces
    labels = [] #numeric IDs
    meme_images = []
    meme_names = []

    label_id = 0
    for filename in os.listdir(MEMES_FOLDER):
        if filename.lower().endswith(('.png', '.jpg', '.jpeg')):
            path = os.path.join(MEMES_FOLDER, filename)
            img = cv2.imread(path)
            if img is None:
                continue
            face, _ = detect_face(img)
            if face is not None:
                faces.append(face)
                labels.append(label_id)
                meme_images.append(img)
                meme_names.append(os.path.splitext(filename)[0])
                label_id+=1
        
    lbph.train(faces, np.array(labels))
    return meme_images, meme_names

def preprocess_face(face_img):
    #Resize and equalize face image for consistency
    face_img = cv2.resize(face_img, (200, 200))
    face_img = cv2.equalizeHist(face_img)
    return face_img

def detect_face(img):
    #Detect the largest face in an image and return the cropped face region as rectangle.
    gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    faces = face_cascade.detectMultiScale(gray, scaleFactor=1.1, minNeighbors=5)
    if len(faces) == 0:
        return None, None
    #Take the largest face as the main one
    x, y, w, h = max(faces, key=lambda rect: rect[2]*rect[3])
    face_img = gray[y:y+h, x:x+w]
    face_img = preprocess_face(face_img)
    return face_img, (x, y, w, h)

#Predict Meme from Webcam Face
def recognize_face(face):
    label, confidence = lbph.predict(face)
    return label, confidence

def show_result(frame, meme_img, meme_name, found, face_rect):
    #Display the webcam frame and meme image side by side, with overlays.
    display_frame = frame.copy()
    if face_rect is not None:
        x, y, w, h = face_rect
        cv2.rectangle(display_frame, (x, y), (x+w, y+h), (0, 255, 0), 2)
    #Resize meme image to match webcam frame height
    if meme_img is not None:
        meme_img_resized = cv2.resize(meme_img, (display_frame.shape[1]//2, display_frame.shape[0]))
        combined = np.hstack((display_frame, meme_img_resized))
    else:
        # If no meme, just show webcam
        combined = display_frame
    # Add text
    if found:
        text = f"MEME FOUND: {meme_name}"
        color = (0, 255, 255)
    else:
        text = "Searching for meme..."
        color = (255, 255, 255)
    cv2.putText(combined, text, (10, 30), cv2.FONT_HERSHEY_SIMPLEX, 1, color, 2)
    cv2.imshow('Finding The Meme', combined)

import random

def main():
    #Load memes
    meme_images, meme_names = load_memes()

    cap = cv2.VideoCapture(0)
    if not cap.isOpened():
        print("Cannot open webcam")
        return

    while True:
        success, frame = cap.read()
        if not success:
            break
        face, rect = detect_face(frame)
        if face is not None:
            label, confidence = recognize_face(face)
            if confidence < 80:  # GOOD MATCH
                meme_img = meme_images[label]
                meme_name = meme_names[label]
                found = True
            else:
                meme_img = None
                meme_name = ""
                found = False
            show_result(frame, meme_img, meme_name, found, rect)

        if cv2.waitKey(1) & 0xFF == ord('q'):
            break
    cap.release()
    cv2.destroyAllWindows()

if __name__ == '__main__':
    main()