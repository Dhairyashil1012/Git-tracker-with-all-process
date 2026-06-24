import cv2


def visualize_tracking(
    frame,
    tracked_objects
):

    for obj in tracked_objects:

        # ==========================================
        # METADATA
        # ==========================================

        x1 = obj["bbox"]["x1"]
        y1 = obj["bbox"]["y1"]
        x2 = obj["bbox"]["x2"]
        y2 = obj["bbox"]["y2"]

        track_id = obj["track_id"]

        primary_class = obj[
            "primary_class_name"
        ]

        classification = obj[
            "secondary_classification"
        ]

        confidence = obj[
            "primary_confidence"
        ]

        frame_number = obj[
            "frame_number"
        ]

        video_file = obj[
            "video_file"
        ]

        # ==========================================
        # LABELS
        # ==========================================

        primary_label = (
            f"Primary: {primary_class}"
        )

        classification_label = (
            f"Classification: {classification}"
        )

        confidence_label = (
            f"Confidence: {confidence:.2f}"
        )

        track_label = (
            f"Track ID: {track_id}"
        )

        frame_label = (
            f"Frame: {frame_number}"
        )

        # ==========================================
        # BOUNDING BOX
        # ==========================================

        cv2.rectangle(
            frame,
            (x1, y1),
            (x2, y2),
            (0, 255, 0),
            2
        )

        # ==========================================
        # FONT SETTINGS
        # ==========================================

        font = cv2.FONT_HERSHEY_SIMPLEX

        font_scale = 0.40

        thickness = 1

        labels = [
            primary_label,
            classification_label,
            confidence_label,
            track_label,
            frame_label
        ]

        max_width = 0

        for text in labels:

            (w, h), _ = cv2.getTextSize(
                text,
                font,
                font_scale,
                thickness
            )

            max_width = max(
                max_width,
                w
            )

        box_height = 80

        start_y = max(
            0,
            y1 - box_height
        )

        # ==========================================
        # LABEL BACKGROUND
        # ==========================================

        cv2.rectangle(
            frame,
            (x1, start_y),
            (
                x1 + max_width + 15,
                y1
            ),
            (0, 255, 0),
            -1
        )

        # ==========================================
        # DRAW TEXT
        # ==========================================

        cv2.putText(
            frame,
            primary_label,
            (x1 + 5, start_y + 15),
            font,
            font_scale,
            (0, 0, 0),
            thickness
        )

        cv2.putText(
            frame,
            classification_label,
            (x1 + 5, start_y + 30),
            font,
            font_scale,
            (0, 0, 0),
            thickness
        )

        cv2.putText(
            frame,
            confidence_label,
            (x1 + 5, start_y + 45),
            font,
            font_scale,
            (0, 0, 0),
            thickness
        )

        cv2.putText(
            frame,
            track_label,
            (x1 + 5, start_y + 60),
            font,
            font_scale,
            (0, 0, 0),
            thickness
        )

        cv2.putText(
            frame,
            frame_label,
            (x1 + 5, start_y + 75),
            font,
            font_scale,
            (0, 0, 0),
            thickness
        )

    return frame