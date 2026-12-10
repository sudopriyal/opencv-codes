import cv2 as cv

cap = cv.VideoCapture(0)
ret, frame = cap.read()

tracker = cv.legacy.TrackerMedianFlow_create()
roi = cv.selectROI("Tracking", frame, False)

tracker.init(frame, roi)

if not cap.isOpened():
    print("Error: Could not open the camera.")
    exit()

while True:
    ret, frame = cap.read()

    if not ret:
        print("Error: Could not read the frame.")
        break

    success, box = tracker.update(frame)

    if success:
        x, y, w, h = [int(v) for v in box]

        cv.rectangle(
            frame,
            (x, y),
            (x + w, y + h),
            (255, 0, 0),
            2
        )
        cv.putText(
            frame,
            "Tracking",
            (20, 40),
            cv.FONT_HERSHEY_SIMPLEX,
            1,
            (0, 255, 0),
            2
        )

    else:
        cv.putText(
            frame,
            "Tracking Failure",
            (20, 40),
            cv.FONT_HERSHEY_SIMPLEX,
            1,
            (0, 0, 255),
            2
        )


    # Print the frames read
    cv.imshow("Frame", frame)

    key = cv.waitKey(1) & 0xFF
    if key == ord('q'):
        break

cap.release()
cv.destroyAllWindows()