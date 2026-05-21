import cv2
def visualize_tracking(
    frame,
    tracked_objects
):

    for obj in tracked_objects:

        x1, y1, x2, y2, track_id, class_name = obj

        x1 = int(x1)
        y1 = int(y1)
        x2 = int(x2)
        y2 = int(y2)

        track_id = int(track_id)

        # =================================================
        # LABEL
        # =================================================

        label = f"{class_name} | ID: {track_id}"

        # =================================================
        # BOUNDING BOX
        # =================================================

        cv2.rectangle(
            frame,
            (x1, y1),
            (x2, y2),
            (0, 255, 0),
            2
        )

        # =================================================
        # TEXT SIZE
        # =================================================

        (text_width, text_height), _ = cv2.getTextSize(
            label,
            cv2.FONT_HERSHEY_SIMPLEX,
            0.7,
            2
        )

        # =================================================
        # LABEL BACKGROUND
        # =================================================

        cv2.rectangle(
            frame,
            (x1, y1 - 35),
            (x1 + text_width + 10, y1),
            (0, 255, 0),
            -1
        )

        # =================================================
        # LABEL TEXT
        # =================================================

        cv2.putText(
            frame,
            label,
            (x1 + 5, y1 - 10),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.7,
            (0, 0, 0),
            2
        )

    return frame