from kafka import KafkaProducer
import json

producer = KafkaProducer(
    bootstrap_servers=["localhost:9092"],
    value_serializer=lambda v: json.dumps(v).encode("utf-8")
)


def send_tracking_data(topic, tracking_data):

    producer.send(
        topic,
        tracking_data
    )

    producer.flush()