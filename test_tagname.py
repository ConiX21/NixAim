from ultralytics import YOLO
import cv2

model = YOLO(r"C:\projects\Robot IA Vision\runs\detect\train-2\weights\best.pt")
frame = cv2.imread(r"C:\projects\Robot IA Vision\captures\images\mw4_000023.jpg")
result = model(frame, imgsz=640, conf=0.3, verbose=False)[0]
print(f"Boxes: {len(result.boxes)}")
for b, c, conf in zip(result.boxes.xyxy.tolist(), result.boxes.cls.tolist(), result.boxes.conf.tolist()):
    print(f"  cls={int(c)} conf={conf:.2f}")