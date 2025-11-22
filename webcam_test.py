import cv2
import numpy as np
import os
import face_recognition
import pickle


CAMERA_INDEX =2

# Load the encoding file
print("Loading Encode File ...")
file = open('EncodeFile.p', 'rb')
encodeListKnownWithNames = pickle.load(file)
file.close()
encodeListKnown, candidateNames = encodeListKnownWithNames
# print(studentIds)
print("Encode File Loaded")



cap = cv2.VideoCapture(CAMERA_INDEX)

while True:
    ret, frame = cap.read()

    #imgS = cv2.resize(frame, (0, 0), None, 0.25, 0.25)
    imgS = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)

    faceCurFrame = face_recognition.face_locations(imgS)
    encodeCurFrame = face_recognition.face_encodings(imgS, faceCurFrame)

    if faceCurFrame:
        for encodeFace, faceLoc in zip(encodeCurFrame, faceCurFrame):
            matches = face_recognition.compare_faces(encodeListKnown, encodeFace)
            faceDis = face_recognition.face_distance(encodeListKnown, encodeFace)   #the lower the distance, the better the match   
            print("matches", matches)
            print("faceDis", faceDis)

            matchIndex = np.argmin(faceDis)
            print("Match Index", matchIndex)

            if matches[matchIndex]:
                print(f"Face recognied: {candidateNames[matchIndex]}")
                y1, x2, y2, x1 = faceLoc
                #y1, x2, y2, x1 = y1 * 4, x2 * 4, y2 * 4, x1 * 4
                cv2.rectangle(frame, (x1,y1), (x2,y2), (0,255,0), 2)
                cv2.putText(frame, f"Name:{candidateNames[matchIndex]}", (x1, y1-6),
                    cv2.FONT_HERSHEY_SIMPLEX, 1, (0,0,255), 2)


    cv2.imshow("face recognition", frame)

    if cv2.waitKey(1) == ord('q'):
        break

cap.release()
cv2.destroyAllWindows()


