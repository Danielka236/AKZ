import cv2
import dlib
import numpy as np
weights_file = 'models/yolov4.weights'
config_file = 'models/yolov4.cfg'
classes_file = 'models/coco.names'
video_file = 'data/bus_sample.mp4'
target_width = 960
with open(classes_file, 'r') as f:
    classes = [line.strip() for line in f.readlines()]
net = cv2.dnn.readNetFromDarknet(config_file, weights_file)
net.setPreferableBackend(cv2.dnn.DNN_BACKEND_OPENCV)
net.setPreferableTarget(cv2.dnn.DNN_TARGET_CPU)
layer_names = net.getLayerNames()
output_layers = net.getUnconnectedOutLayersNames()
cap = cv2.VideoCapture(video_file)
ret, frame = cap.read()
h, w = frame.shape[:2]
scale = target_width / w
dim = (target_width, int(h * scale))
frame = cv2.resize(frame, dim)
height, width = frame.shape[:2]
blob = cv2.dnn.blobFromImage(frame, 1/255, (608, 608), (0, 0, 0), True, crop=False)
net.setInput(blob)
outs = net.forward(output_layers)
boxes = []
confidences = []
for out in outs:
    for detection in out:
        scores = detection[5:]
        class_id = np.argmax(scores)
        confidence = scores[class_id] 
        if classes[class_id] == 'bus' and confidence > 0.25:
            center_x = int(detection[0] * width)
            center_y = int(detection[1] * height)
            w_box = int(detection[2] * width)
            h_box = int(detection[3] * height)
            x = int(center_x - w_box / 2)
            y = int(center_y - h_box / 2)
            boxes.append([x, y, w_box, h_box])
            confidences.append(float(confidence))
indexes = cv2.dnn.NMSBoxes(boxes, confidences, 0.25, 0.45)
target_box = None
max_confidence = 0.0
debug_frame = frame.copy()
if len(indexes) > 0:
    for i in indexes.flatten():
        conf = confidences[i]
        x, y, w_box, h_box = boxes[i]
        cv2.rectangle(debug_frame, (x, y), (x + w_box, y + h_box), (0, 255, 255), 2)
        cv2.putText(debug_frame, f"{conf:.2f}", (x, y - 5), 
                    cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 255, 255), 2)
        if conf > max_confidence:
            max_confidence = conf
            target_box = boxes[i]
    tx, ty, tw, th = target_box
    cv2.rectangle(debug_frame, (tx, ty), (tx + tw, ty + th), (0, 255, 0), 3)
    cv2.putText(debug_frame, "TARGET", (tx, ty - 20), 
                cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 0, 255), 2)
    cv2.imshow("1. All Detections", debug_frame)
    cv2.waitKey(0)
    cv2.destroyWindow("1. All Detections")