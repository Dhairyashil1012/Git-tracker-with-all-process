import cv2



def preprocess(video_path):

    cap = cv2.VideoCapture(video_path)

    if not cap.isOpened():

        print("[ERROR] Could not open video.")
        return

    while True:

        ret, frame = cap.read()

        if not ret:
            break

        resized_frame = cv2.resize(
            frame,
            (640, 640),
            interpolation=cv2.INTER_AREA
        )

        yield resized_frame

    cap.release()
