import numpy as np
from process.sort import Sort
from process.visualization import visualize_tracking
tracker = Sort(
    max_age=30,
    min_hits=5,
    iou_threshold=0.2
)
CONF_THRESHOLD = 0.5

def postprocess(frame, results):

    result = results[0]

    boxes = result.boxes.xyxy.cpu().numpy()
    scores = result.boxes.conf.cpu().numpy()
    class_ids = result.boxes.cls.cpu().numpy()

    detections = []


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


    sort_detections = detections[:, :5]

    tracked_objects = tracker.update(
        sort_detections
    )


    tracked_results = []

    for track, detection in zip(
        tracked_objects,
        detections
    ):

        x1, y1, x2, y2, track_id = track

        class_id = int(detection[5])


        class_name = result.names[class_id]

        tracked_results.append([
            x1,
            y1,
            x2,
            y2,
            track_id,
            class_name
        ])


    output_frame = visualize_tracking(
        frame,
        tracked_results
    )

    return output_frame
