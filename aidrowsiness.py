from scipy.spatial import distance as dist
from imutils.video import VideoStream
from imutils import face_utils
from threading import Thread
import numpy as np
import argparse
import imutils
import time
import dlib
import cv2
import os

import pyttsx3

# Global flag to control if the TTS engine is currently busy speaking
TTS_BUSY = False 

def alarm(msg, is_continuous=False):
    """
    Function to run text-to-speech alarm in a separate thread.
    Uses engine.say() and engine.runAndWait() while ensuring only one TTS loop is running.
    """
    global alarm_status
    global alarm_status2
    global saying
    global TTS_BUSY

    # Re-initialize the engine inside the thread for safety, 
    # but check if another TTS operation is already pending
    engine = pyttsx3.init() 

    if is_continuous:
        # --- Drowsiness Alarm Loop ---
        while alarm_status:
            if not TTS_BUSY:
                print('call: Drowsiness Alarm - Speaking')
                TTS_BUSY = True
                engine.say(msg)
                engine.runAndWait()
                TTS_BUSY = False
            else:
                # Wait briefly if another speech thread is busy
                time.sleep(0.5) 

    else:
        # --- Yawn Warning (Single event) ---
        if alarm_status2 and not TTS_BUSY:
            print('call: Yawn Warning - Speaking')
            TTS_BUSY = True
            saying = True
            engine.say(msg)
            engine.runAndWait()
            saying = False
            TTS_BUSY = False


def eye_aspect_ratio(eye):
    """Calculates the Eye Aspect Ratio (EAR) given 6 points of an eye contour."""
    # compute the euclidean distances between the two sets of
    # vertical eye landmarks (x, y)-coordinates
    A = dist.euclidean(eye[1], eye[5])
    B = dist.euclidean(eye[2], eye[4])

    # compute the euclidean distance between the horizontal
    # eye landmark (x, y)-coordinates
    C = dist.euclidean(eye[0], eye[3])

    # compute the eye aspect ratio
    ear = (A + B) / (2.0 * C)

    return ear

def final_ear(shape):
    """Extracts eye coordinates and computes the average EAR for both eyes."""
    # grab the indexes of the facial landmarks for the left and
    # right eye, respectively
    (lStart, lEnd) = face_utils.FACIAL_LANDMARKS_IDXS["left_eye"]
    (rStart, rEnd) = face_utils.FACIAL_LANDMARKS_IDXS["right_eye"]

    # extract the left and right eye (x, y)-coordinates
    leftEye = shape[lStart:lEnd]
    rightEye = shape[rStart:rEnd]

    # compute the eye aspect ratio for both eyes
    leftEAR = eye_aspect_ratio(leftEye)
    rightEAR = eye_aspect_ratio(rightEye)

    # average the eye aspect ratio together
    ear = (leftEAR + rightEAR) / 2.0
    return (ear, leftEye, rightEye)

def lip_distance(shape):
    """Calculates the distance between the upper and lower lip (for yawn detection)."""
    # Use 12 points for the lip contour (Dlib indices 48-67)
    
    # Extract points for the upper and lower inner/outer lip portions
    top_lip = shape[50:53]
    top_lip = np.concatenate((top_lip, shape[61:64]))

    low_lip = shape[56:59]
    low_lip = np.concatenate((low_lip, shape[65:68]))

    # Calculate the mean y-coordinate for the upper and lower lip sections
    top_mean = np.mean(top_lip, axis=0)
    low_mean = np.mean(low_lip, axis=0)

    # Calculate the vertical distance between the means
    distance = abs(top_mean[1] - low_mean[1])
    return distance


ap = argparse.ArgumentParser()
ap.add_argument("-w", "--webcam", type=int, default=0,
                help="index of webcam on system")
args = vars(ap.parse_args())

# --- Constants and Globals ---
EYE_AR_THRESH = 0.3
EYE_AR_CONSEC_FRAMES = 30
YAWN_THRESH = 20
alarm_status = False
alarm_status2 = False
saying = False
COUNTER = 0

print("-> Loading the predictor and detector...")
detector = cv2.CascadeClassifier("frontalface.xml")    # Faster but less accurate
predictor = dlib.shape_predictor('facial_landmark.dat')


print("-> Starting Video Stream")
vs = VideoStream(src=args["webcam"]).start()
time.sleep(1.0) # Give camera time to warm up

while True:

    frame = vs.read()
    
    # Robust check for empty frame
    if frame is None:
        print("Warning: Received empty frame. Exiting stream.")
        break
    
    frame = imutils.resize(frame, width=450)
    gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)

    # Use the Cascade Classifier to detect faces
    rects = detector.detectMultiScale(gray, scaleFactor=1.1, 
        minNeighbors=5, minSize=(30, 30),
        flags=cv2.CASCADE_SCALE_IMAGE)

    # Loop over the detected faces
    for (x, y, w, h) in rects:
        
        # Error handling for dlib prediction issues
        try:
            # Convert OpenCV's bounding box coordinates to a dlib rectangle object
            rect = dlib.rectangle(int(x), int(y), int(x + w),int(y + h))
            
            # Predict the 68 facial landmarks
            shape = predictor(gray, rect)
            shape = face_utils.shape_to_np(shape)
        except RuntimeError as e:
            # Catches the "Unsupported image type" error or similar dlib issues.
            print(f"Prediction Error on frame: {e}. Skipping face detection for this frame.")
            continue 

        # Calculate Eye Aspect Ratio and get eye contours
        eye = final_ear(shape)
        ear = eye[0]
        leftEye = eye [1]
        rightEye = eye[2]

        # Calculate Lip Distance
        distance = lip_distance(shape)

        # Draw Eye Contours
        leftEyeHull = cv2.convexHull(leftEye)
        rightEyeHull = cv2.convexHull(rightEye)
        cv2.drawContours(frame, [leftEyeHull], -1, (0, 255, 0), 1)
        cv2.drawContours(frame, [rightEyeHull], -1, (0, 255, 0), 1)

        # Draw Lip Contour
        lip = shape[48:60]
        cv2.drawContours(frame, [lip], -1, (0, 255, 0), 1)

        # --- Drowsiness Logic (Eyes) ---
        if ear < EYE_AR_THRESH:
            COUNTER += 1

            if COUNTER >= EYE_AR_CONSEC_FRAMES:
                if alarm_status == False:
                    alarm_status = True
                    # Pass is_continuous=True for the drowsiness alarm
                    t = Thread(target=alarm, args=('wake up sir', True))
                    t.deamon = True
                    t.start()

                cv2.putText(frame, "DROWSINESS ALERT!", (10, 30),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 0, 255), 2)

        else:
            COUNTER = 0
            alarm_status = False

        # --- Yawn Logic (Mouth) ---
        if (distance > YAWN_THRESH):
                cv2.putText(frame, "Yawn Alert", (10, 60), # Moved position
                            cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 0, 255), 2)
                if alarm_status2 == False and saying == False:
                    alarm_status2 = True
                    # Pass is_continuous=False for the yawn warning
                    t = Thread(target=alarm, args=('take some fresh air sir if you are feeling drowsy', False))
                    t.deamon = True
                    t.start()
        else:
            alarm_status2 = False

        # --- Display Metrics ---
        cv2.putText(frame, "EYE: {:.2f}".format(ear), (300, 30),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 0, 255), 2)
        cv2.putText(frame, "YAWN: {:.2f}".format(distance), (300, 60),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 0, 255), 2)


    cv2.imshow("Frame", frame)
    key = cv2.waitKey(1) & 0xFF

    if key == ord("q"):
        break

# --- Cleanup ---
cv2.destroyAllWindows()
vs.stop()
