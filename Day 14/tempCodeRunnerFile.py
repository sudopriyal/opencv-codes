import cv2 as cv
import numpy as np
from collections import deque
import time

cap = cv.VideoCapture(0)
if not cap.isOpened():
    print("Camera not accessible")
    exit()

cv.namedWindow('Trackbars')
cv.imshow("Trackbars", np.zeros((90, 400), dtype=np.uint8))

def nothing(x):
    pass

cv.createTrackbar("LH", "Trackbars", 0, 179, nothing)
cv.createTrackbar("LS", "Trackbars", 0, 255, nothing)
cv.createTrackbar("LV", "Trackbars", 0, 255, nothing)
cv.createTrackbar("UH", "Trackbars", 179, 179, nothing)
cv.createTrackbar("US", "Trackbars", 255, 255, nothing)
cv.createTrackbar("UV", "Trackbars", 255, 255, nothing)

kernel = np.ones((5,5), np.uint8)

trail_points = deque(maxlen=30)
center_points = deque(maxlen=5)

prev_time = time.time()

while True:
    ret, frame = cap.read()
    if not ret:
        print("An error occurred")
        break
    
    hsv = cv.cvtColor(frame, cv.COLOR_BGR2HSV)

    lh = cv.getTrackbarPos("LH", "Trackbars")
    ls = cv.getTrackbarPos("LS", "Trackbars")
    lv = cv.getTrackbarPos("LV", "Trackbars")
    uh = cv.getTrackbarPos("UH", "Trackbars")
    us = cv.getTrackbarPos("US", "Trackbars")
    uv = cv.getTrackbarPos("UV", "Trackbars")

    lower_bound = np.array([lh, ls, lv])
    upper_bound = np.array([uh, us, uv])

    mask = cv.inRange(hsv, lower_bound, upper_bound)
    opened = cv.morphologyEx(mask, cv.MORPH_OPEN, kernel)

    contours, hierarchy = cv.findContours(opened, cv.RETR_EXTERNAL, cv.CHAIN_APPROX_SIMPLE)

    largest = None
    max_area = 0

    for cnt in contours:
        if cv.contourArea(cnt) > max_area:
            largest = cnt
            max_area = cv.contourArea(cnt)
    
    if largest is not None:
        x, y, w, h = cv.boundingRect(largest)

        cx = x + w // 2
        cy = y + h // 2

        center_points.append((cx, cy))

        avg_x = int(np.mean([p[0] for p in center_points]))
        avg_y = int(np.mean([p[1] for p in center_points]))

        trail_points.append((avg_x, avg_y))

        cv.rectangle(frame, (x, y), (x + w, y + h), (0, 255, 0), 2)

        cv.circle(frame, (avg_x, avg_y), 5, (0, 0, 255), -1)

        for i in range(1, len(trail_points)):
            cv.line(
                frame,
                trail_points[i - 1],
                trail_points[i],
                (255, 0, 0),
                2
            )


    curr_time = time.time()
    fps = 1 / (curr_time - prev_time)
    prev_time = curr_time
    cv.putText(frame, f"FPS: {int(fps)}", (10,30), cv.FONT_HERSHEY_SIMPLEX, 1, (0,255,0), 2)

    cv.imshow("Frame", frame)
    cv.imshow("Mask", opened)

    if cv.waitKey(1) & 0xFF == ord('q'):
        break

cap.release()
cv.destroyAllWindows()