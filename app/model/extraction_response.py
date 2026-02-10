from pydantic import BaseModel, Field


class ExtractedEntity(BaseModel):
    name: str
    entity_type: str  # character, location, object, faction
    sub_type: str = ""
    description: str = ""
    confidence: float = 1.0
    spacy_label: str = ""  # PER, LOC, ORG, MISC
    start_char: int = 0
    end_char: int = 0


class ExtractedStateChange(BaseModel):
    entity_name: str
    state_key: str
    category: str = "physical"
    state_value: str = ""
    severity: float = 0.5
    implications: list[str] = Field(default_factory=list)
    supersedes: str = ""


class ExtractedRelationship(BaseModel):
    source_name: str
    target_name: str
    relationship_type: str # LOCATED_AT, OWNS, ALLIED_TO, HOSTILE_TO, etc.
    details: str = ""


class ExtractedEvent(BaseModel):
    description: str
    caused_by: str = ""
    affected_entities: list[str] = Field(default_factory=list)
    event_type: str = "" # combat, discovery, dialogue, travel, death, etc.


class ExtractedKnowledge(BaseModel):
    character_name: str
    subject_name: str
    knowledge_type: str = "knows_about" # knows_about, suspects, witnessed, deceived_about
    details: str = ""


class ExtractionResponse(BaseModel):
    entities: list[ExtractedEntity] = Field(default_factory=list)
    state_changes: list[ExtractedStateChange] = Field(default_factory=list)
    relationships: list[ExtractedRelationship] = Field(default_factory=list)
    events: list[ExtractedEvent] = Field(default_factory=list)
    knowledge_updates: list[ExtractedKnowledge] = Field(default_factory=list)
    facts: list[str] = Field(default_factory=list)
    language: str = "it"
    sentences_analyzed: int = 0
    processing_time_ms: float = 0.0


class BatchExtractionResponse(BaseModel):
    results: list[ExtractionResponse]
    total_processing_time_ms: float = 0.0