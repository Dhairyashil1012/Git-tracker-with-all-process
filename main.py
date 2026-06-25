import os
import sys
import cv2

from process.modelload import load_model
from process.preprocess import preprocess
from process.postprocess import postprocess


import torch
import torch
import onnxruntime as ort

print("=" * 60)
print("PyTorch CUDA :", torch.cuda.is_available())
print("Torch GPU    :", torch.cuda.get_device_name(0))
print("ONNX Provider:", ort.get_available_providers())
print("=" * 60)

DEVICE = "cuda:0" if torch.cuda.is_available() else "cpu"

def inference(frame, model):

    results = model.predict(
        source=frame,
        device=DEVICE,
        imgsz=640,
        half=True,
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

    while True:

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
                cv2.destroyAllWindows()
                return

# ==========================================
# DRIVER CODE
# ==========================================

if __name__ == "__main__":

    main()