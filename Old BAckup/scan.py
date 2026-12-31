import cv2

cap = cv2.VideoCapture(0, cv2.CAP_MSMF)
cap.set(cv2.CAP_PROP_FRAME_WIDTH, 1920)
cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 1080)
cap.set(cv2.CAP_PROP_FPS, 60)

# Certaines Elgato exigent MJPG pour le 1080p sur USB
cap.set(cv2.CAP_PROP_FOURCC, cv2.VideoWriter_fourcc(*'MJPG'))

ret, frame = cap.read()
print("Résolution:", frame.shape)
print("FPS:", cap.get(cv2.CAP_PROP_FPS))
cap.release()