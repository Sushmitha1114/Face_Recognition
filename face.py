import cv2
#from PIL import Image
import numpy as np
import face_recognition


## step1:Load known faces
known_image = cv2.imread("images/sush.jpg")
known_image = cv2.cvtColor(known_image, cv2.COLOR_BGR2RGB)
known_encoding = face_recognition.face_encodings(known_image)[0]

known_face_encoding = [known_encoding]
known_face_names = ["Bangramnasush"]

# step2:
test_image = cv2.imread("images/sush2.jpg")
rgb_image = cv2.cvtColor(test_image,cv2.COLOR_BGR2RGB)


## LET US FIND THE LOCATION OF THE FACES

face_locations = face_recognition.face_locations(rgb_image)
face_encodings = face_recognition.face_encodings(rgb_image, face_locations)

### Loop over eeaxch page

for (top,right,bottom,left), face_encoding in zip(face_locations,face_encodings):
    matches = face_recognition.compare_faces(known_face_encoding,face_encoding)
    name = "Uknown"
    if True in matches:
        first_match_index = matches.index(True)
        name = known_face_names[first_match_index]
    cv2.rectangle(test_image,(left,top),(right,bottom), (0,255,0),2)

    cv2.rectangle(test_image, (left, top - 35), (right, top), (0, 255, 0), cv2.FILLED)
    cv2.putText(test_image, name, (left + 6, top - 6), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (255,255,255),2)


## showing the imaege wirth thedetected faces
cv2.imshow("detected faces", test_image)
cv2.waitKey(0)
cv2.destroyAllWindows()

