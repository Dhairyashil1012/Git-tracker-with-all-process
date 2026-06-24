# from kafka import KafkaConsumer
# import json

# consumer = KafkaConsumer(
#     "tracking_metadata",
#     bootstrap_servers=["localhost:9092"],
#     auto_offset_reset="earliest",
#     group_id="tracking-group",
#     value_deserializer=lambda x: json.loads(
#         x.decode("utf-8")
#     )
# )

# print("Waiting for messages...\n")

# for message in consumer:

#     data = message.value

#     print("Timestamp:", data["timestamp"])

#     for obj in data["objects"]:

#         print(
#             f"ID={obj['track_id']} "
#             f"Class={obj['class_name']} "
#             f"BBox={obj['bbox']}"
#         )

#     print("-" * 50)



from kafka import KafkaConsumer
import json

consumer = KafkaConsumer(
    "tracking_metadata",  # same topic as producer
    bootstrap_servers=["localhost:9092"],
    auto_offset_reset="earliest",
    group_id="tracking-group",
    value_deserializer=lambda x: json.loads(
        x.decode("utf-8")
    )
)

print("Waiting for messages...\n")

for message in consumer:

    data = message.value

    print("\n========== OBJECT ==========")

    print(
        f"Video File          : {data['video_file']}"
    )

    print(
        f"File Type           : {data['file_type']}"
    )

    print(
        f"Frame Number        : {data['frame_number']}"
    )

    print(
        f"Track ID            : {data['track_id']}"
    )

    print(
        f"Primary Class ID    : {data['primary_class_id']}"
    )

    print(
        f"Primary Class       : {data['primary_class_name']}"
    )

    print(
        f"Confidence          : {data['primary_confidence']:.4f}"
    )

    print(
        f"Classification      : "
        f"{data['secondary_classification']}"
    )

    print(
        f"BBox                : "
        f"{data['bbox']}"
    )

    print(
        f"Width               : {data['width']}"
    )

    print(
        f"Height              : {data['height']}"
    )

    print(
        f"Center X            : {data['center_x']}"
    )

    print(
        f"Center Y            : {data['center_y']}"
    )

    print("=" * 40)