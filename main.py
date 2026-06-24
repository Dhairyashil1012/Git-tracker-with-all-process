import os
import sys
import cv2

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

    # ==========================================
    # VIDEO FILE INFO
    # ==========================================

    video_file_name = os.path.basename(
        video_path
    )

    print(
        f"\nProcessing Video: "
        f"{video_file_name}\n"
    )

    # ==========================================
    # LOAD MODEL
    # ==========================================

    model = load_model()

    frame_number = 0

    # ==========================================
    # PROCESS VIDEO
    # ==========================================

    for frame in preprocess(video_path):

        frame_number += 1

        results = inference(
            frame,
            model
        )

        output_frame = postprocess(
            frame=frame,
            results=results,
            frame_number=frame_number,
            video_file_name=video_file_name
        )

        cv2.imshow(
            "YOLO + SORT + Classification",
            output_frame
        )

        key = cv2.waitKey(1)

        if key == ord('q'):
            break

    cv2.destroyAllWindows()


# ==========================================
# DRIVER CODE
# ==========================================

if __name__ == "__main__":

    main()