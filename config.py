import os

DATABASE_URL = os.getenv("DATABASE_URL", "sqlite:///./hospital_twin.db")
REDIS_URL = os.getenv("REDIS_URL", "redis://localhost:6379/0")
KAFKA_BOOTSTRAP = os.getenv("KAFKA_BOOTSTRAP", "localhost:9092")
NEO4J_URI = os.getenv("NEO4J_URI", "bolt://localhost:7687")
NEO4J_USER = os.getenv("NEO4J_USER", "neo4j")
NEO4J_PASSWORD = os.getenv("NEO4J_PASSWORD", "password")
JWT_SECRET = os.getenv("JWT_SECRET", "demo-secret-change-me")
OLLAMA_URL = os.getenv("OLLAMA_URL", "http://localhost:11434")
JWT_ALGORITHM = "HS256"
ACCESS_TOKEN_MINUTES = 60
