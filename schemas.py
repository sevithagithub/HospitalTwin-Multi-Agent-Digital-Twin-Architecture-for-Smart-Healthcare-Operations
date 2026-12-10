from pydantic import BaseModel, Field

class LoginRequest(BaseModel):
    username: str
    password: str

class EventRequest(BaseModel):
    event_type: str
    payload: dict = Field(default_factory=dict)

class SimulationRequest(BaseModel):
    scenario: str
    severity: float = Field(default=0.5, ge=0, le=1)

class ChatRequest(BaseModel):
    question: str
