import json
from .config import KAFKA_BOOTSTRAP

def publish_event(event_type, payload):
    try:
        from kafka import KafkaProducer
        producer = KafkaProducer(
            bootstrap_servers=KAFKA_BOOTSTRAP,
            value_serializer=lambda v: json.dumps(v).encode("utf-8")
        )
        producer.send("hospital-events", {"event_type": event_type, "payload": payload})
        producer.flush()
        return {"published": True, "bus": "kafka"}
    except Exception:
        # Local demo fallback: the event is still processed by the Digital Twin.
        return {"published": False, "bus": "local-fallback"}
