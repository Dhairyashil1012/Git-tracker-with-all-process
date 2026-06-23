import os
import sys
import cv2
import numpy as np

from ultralytics import YOLO
from process.sort import Sort
from process.modelload import load_model
from process.preprocess import preprocess
from process.postprocess import postprocess




def inference(frame, model):

    results = model.predict(
        frame,
        verbose=False
    )

    return results




def main():

    if len(sys.argv) < 2:

        print("\nUsage:")
        print("python main.py <video_path>\n")

        sys.exit()

    video_path = sys.argv[1]

    if not os.path.exists(video_path):

        print("\n[ERROR] Video file not found.")
        sys.exit()

    model = load_model()

    for frame in preprocess(video_path):

        results = inference(
            frame,
            model
        )

        output_frame = postprocess(
            frame,
            results
        )

        cv2.imshow(
            "YOLO + SORT Tracking",
            output_frame
        )

        key = cv2.waitKey(1)

        if key == ord('q'):
            break

    cv2.destroyAllWindows()

# =========================================================
# DRIVER CODE
# =========================================================

if __name__ == "__main__":

    main()