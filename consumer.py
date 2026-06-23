from kafka import KafkaConsumer
import json

consumer = KafkaConsumer(
    "tracking_metadata",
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

    print("Timestamp:", data["timestamp"])

    for obj in data["objects"]:

        print(
            f"ID={obj['track_id']} "
            f"Class={obj['class_name']} "
            f"BBox={obj['bbox']}"
        )

    print("-" * 50)