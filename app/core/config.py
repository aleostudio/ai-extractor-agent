import os
import json
from dotenv import load_dotenv


# Load env vars from .env file
load_dotenv()


class Settings:

    # App config
    APP_NAME: str = os.getenv("APP_NAME", "AI extractor agent")
    APP_DESC: str = os.getenv("APP_DESC", "NLP entity extraction for italian narrative text")
    APP_VERSION: str = os.getenv("APP_VERSION", "0.1.0")
    APP_HOST: str = os.getenv("APP_HOST", "0.0.0.0")
    APP_PORT: int = int(os.getenv("APP_PORT", 9501))
    APP_LOG_LEVEL: str = os.getenv("APP_LOG_LEVEL", "info")

    # SpaCy model
    SPACY_MODEL: str = os.getenv("SPACY_MODEL", "it_core_news_lg")

    # Extraction config
    ENABLE_DEPENDENCY_PARSE: bool = os.getenv("ENABLE_DEPENDENCY_PARSE", "True").lower() == "true"


# Instance
settings = Settings()
