import cv2
import face_recognition
import pickle
import os



#import candidate images into list
folderPath='/home/ranjitha/track_nd_monitor/mine/Images'
pathList = os.listdir(folderPath)   
#print(pathList)                 #['Sir.jpg', 'Ranjitha.jpg', 'Mani.jpg']
imgList = []
candidateNames = []
for path in pathList:
    imgList.append(cv2.imread(os.path.join(folderPath, path)))      #contains image array
    candidateNames.append(os.path.splitext(path)[0])
    #print(path)         #['Sir.jpg', 'Ranjitha.jpg', 'Mani.jpg'] point at one after another
    #print(os.path.splitext(path))[0]        #sparates from .jpg and picking only name


print(candidateNames)

def findEncodings(imagesList):
    encodeList = []
    for img in imagesList:
        img =cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
        encode = face_recognition.face_encodings(img)[0]
        encodeList.append(encode)

    return encodeList

print("Encoding Started ...")
encodeListKnown = findEncodings(imgList)
encodeListKnownWithNames = [encodeListKnown, candidateNames]
print("Encoding Complete")

file = open("EncodeFile.p", 'wb')
pickle.dump(encodeListKnownWithNames, file)
file.close()
print("File Saved")


