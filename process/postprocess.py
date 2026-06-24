import numpy as np

from process.sort import Sort
from process.visualization import visualize_tracking
from process.classifier import classify
from process.kafka_producer import send_tracking_data
TOPIC_NAME = "tracking_metadata"
tracker = Sort(
    max_age=30,
    min_hits=5,
    iou_threshold=0.2
)

CONF_THRESHOLD = 0.5

# Store classification result for each track
classification_cache = {}


def postprocess(
    frame,
    results,
    frame_number,
    video_file_name
):

    result = results[0]

    boxes = result.boxes.xyxy.cpu().numpy()
    scores = result.boxes.conf.cpu().numpy()
    class_ids = result.boxes.cls.cpu().numpy()

    detections = []

    # ==========================================
    # YOLO DETECTIONS
    # ==========================================

    for box, score, class_id in zip(
        boxes,
        scores,
        class_ids
    ):

        if score < CONF_THRESHOLD:
            continue

        x1, y1, x2, y2 = box

        detections.append([
            x1,
            y1,
            x2,
            y2,
            score,
            class_id
        ])

    if len(detections) == 0:

        detections = np.empty((0, 6))

    else:

        detections = np.array(detections)

    # ==========================================
    # SORT TRACKER
    # ==========================================

    if len(detections) == 0:

        tracked_objects = np.empty((0, 5))

    else:

        sort_detections = detections[:, :5]

        tracked_objects = tracker.update(
            sort_detections
        )

    tracked_results = []

    # ==========================================
    # TRACK + CLASSIFICATION + METADATA
    # ==========================================

    for track, detection in zip(
        tracked_objects,
        detections
    ):

        x1, y1, x2, y2, track_id = track

        confidence = float(detection[4])

        class_id = int(detection[5])

        detection_label = result.names[class_id]

        x1i = max(0, int(x1))
        y1i = max(0, int(y1))
        x2i = min(frame.shape[1], int(x2))
        y2i = min(frame.shape[0], int(y2))

        crop = frame[
            y1i:y2i,
            x1i:x2i
        ]

        track_id = int(track_id)

        # ==========================================
        # SECONDARY CLASSIFICATION
        # ==========================================

        if track_id not in classification_cache:

            classification_cache[
                track_id
            ] = classify(crop)

        classification_label = (
            classification_cache[
                track_id
            ]
        )

        # ==========================================
        # SPATIAL METADATA
        # ==========================================

        width = int(x2 - x1)
        height = int(y2 - y1)

        center_x = int(
            (x1 + x2) / 2
        )

        center_y = int(
            (y1 + y2) / 2
        )

        # ==========================================
        # KAFKA METADATA
        # ==========================================

        metadata = {

            "video_file":
                video_file_name,

            "file_type":
                video_file_name.split(".")[-1],

            "frame_number":
                frame_number,

            "track_id":
                track_id,

            "primary_class_id":
                class_id,

            "primary_class_name":
                detection_label,

            "primary_confidence":
                round(
                    confidence,
                    4
                ),

            "secondary_classification":
                classification_label,

            "bbox": {

                "x1": int(x1),
                "y1": int(y1),
                "x2": int(x2),
                "y2": int(y2)
            },

            "width":
                width,

            "height":
                height,

            "center_x":
                center_x,

            "center_y":
                center_y
        }

        # ==========================================
        # DEBUG / KAFKA SEND
        # ==========================================
        print(metadata)

        send_tracking_data(
            TOPIC_NAME,
            metadata
        )

        tracked_results.append(
            metadata
        )

    # ==========================================
    # VISUALIZATION
    # ==========================================

    output_frame = visualize_tracking(
        frame,
        tracked_results
    )

    return output_frame