from pydantic import BaseModel, Field


class ExtractionRequest(BaseModel):    
    text: str
    namespace: str = ""
    known_entity_names: list[str] = Field(default_factory=list)
    language: str = "it"


class BatchExtractionRequest(BaseModel):
    items: list[ExtractionRequest]
