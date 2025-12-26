import cv2
from ultralytics import YOLO
import datetime
import time
import os

video_path = 'test_v'
if not video_path:
    os.makedirs(video_path)

image = 'image_test_v'
if not image:
    os.makedirs(image)


model = YOLO('yolov8n.pt')
classes = ['person','phone','car']
start_fps = time.time()

cap = cv2.VideoCapture(0)
if not  cap.isOpened():
    print('Not found')
    exit(0)

frame_width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
frame_height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
frame_fps = int(cap.get(cv2.CAP_PROP_FPS))

date = datetime.datetime.now().strftime('%Y%m%d_%H%M%S')
fourcc =cv2.VideoWriter_fourcc(*'mp4v')

video_name = f'{video_path}/{date}.mp4'
out = cv2.VideoWriter(video_name, fourcc, frame_fps, (frame_width, frame_height))

while True:
    ret,frame = cap.read()
    if not ret:
        print('Frame not found')
        break

    result = model(frame)


    for i in result:
        for n in i.boxes:
            cls = int(n.cls[0])
            label = model.names[cls]
            conf = float(n.conf)

            if not  label in  classes:
             continue

            x,y,w,h = n.boxes = map(int, n.xyxy[0])
            cv2.rectangle(frame,(x,y),(w,h),(255,255,0),2)

            cv2.putText(frame,f'motion_web',(10,70),
                        cv2.FONT_HERSHEY_SIMPLEX,1,(255,255,255),2)

            cv2.putText(frame,datetime.datetime.now().strftime('%Y%m%d_%H%M%S'),(30,30),
                        cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 255, 255), 2)


            cv2.putText(frame,f'{label}: {conf:.2f}',(x,y-10),
                        cv2.FONT_HERSHEY_SIMPLEX,1,(0,255,0),2)

            end_fps = time.time()
            fps = 1 / end_fps - start_fps

            cv2.putText(frame,f'FPS: {float(frame_fps)}',(10,120),
                        cv2.FONT_HERSHEY_SIMPLEX,1,(0,255,0),2)

            cv2.imshow('Video',frame)
            out.write(frame)

            key = cv2.waitKey(1) & 0xFF

            if key == ord('c'):
                break
            elif key == ord('s'):
                print('Запис кети ')
                out.write(frame)
            elif key == ord('s'):
                print('скрин болду')
                imsge_name = f'image_{date}.jpg'
                cv2.imwrite(f'{image}/{imsge_name}', frame)
            else:
                cv2.imshow(video_name, frame)


out.write(frame)
cv2.destroyAllWindows()
cap.release()