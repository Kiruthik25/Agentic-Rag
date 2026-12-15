import os
from dotenv import load_dotenv

# Load environment variables
load_dotenv()

class Settings:
    # Local extraction policies and resource limits.
    INGESTION_MAX_BYTES = int(os.getenv("INGESTION_MAX_BYTES", "52428800"))
    INGESTION_MAX_PAGES = int(os.getenv("INGESTION_MAX_PAGES", "1000"))
    INGESTION_TIMEOUT = float(os.getenv("INGESTION_TIMEOUT", "120"))
    INGESTION_CHUNK_SIZE = int(os.getenv("INGESTION_CHUNK_SIZE", "1500"))
    INGESTION_ALLOW_PARTIAL = os.getenv("INGESTION_ALLOW_PARTIAL", "false").lower() == "true"
    INGESTION_TEXT_ENCODING = os.getenv("INGESTION_TEXT_ENCODING", "utf-8-sig")
    INGESTION_FALLBACK_ENCODING = os.getenv("INGESTION_FALLBACK_ENCODING")
    INGESTION_HTML_FILTER_BOILERPLATE = os.getenv("INGESTION_HTML_FILTER_BOILERPLATE", "true").lower() == "true"
    INGESTION_OCR_ENABLED = os.getenv("INGESTION_OCR_ENABLED", "false").lower() == "true"
    INGESTION_OCR_LANGUAGE = os.getenv("INGESTION_OCR_LANGUAGE", "eng")
    INGESTION_OCR_TIMEOUT = float(os.getenv("INGESTION_OCR_TIMEOUT", "30"))
    INGESTION_OCR_MAX_PIXELS = int(os.getenv("INGESTION_OCR_MAX_PIXELS", "20000000"))
    INGESTION_PDF_PASSWORD = os.getenv("INGESTION_PDF_PASSWORD")
    # --- GEMINI EMBEDDINGS ---
    GEMINI_API_KEY = os.getenv("GEMINI_API_KEY")

    # --- VECTOR DB (QDRANT) ---
    QDRANT_URL = os.getenv("QDRANT_CLUSTER_ENDPOINT")
    QDRANT_API_KEY = os.getenv("QDRANT_API_KEY")
    QDRANT_COLLECTION = "enterprise_rag"

    # --- REASONING ENGINE (GROQ) ---
    GROQ_API_KEY = os.getenv("GROQ_API_KEY")
    GROQ_MODEL = "openai/gpt-oss-120b"
    CONVERSATIONAL_MAX_TOKENS = 256
    GROQ_FALLBACK_API_KEY = os.getenv("GROQ_FALLBACK_API_KEY")

    # --- LLM GATEWAY (PORTKEY) ---
    PORTKEY_API_KEY = os.getenv("PORTKEY_API_KEY")
    GROQ_SLUG =  "rag"     # primary: @rag/llama-3.3-70b-versatile
    GROQ_SLUG_2 = "brag"  # fallback: @brag/llama-3.1-8b-instant

    
    # --- OBSERVABILITY ---
    LANGSMITH_TRACING = os.getenv("LANGSMITH_TRACING", "false")
    LANGSMITH_API_KEY = os.getenv("LANGSMITH_API_KEY")
    LANGSMITH_PROJECT = os.getenv("LANGSMITH_PROJECT", "rag_scale_test")
    LANGSMITH_ENDPOINT = os.getenv("LANGSMITH_ENDPOINT", "https://api.smith.langchain.com")

# Apply LangChain environment variables for automatic tracing
os.environ["LANGCHAIN_TRACING_V2"] = os.getenv("LANGSMITH_TRACING", "false")
os.environ["LANGCHAIN_API_KEY"] = os.getenv("LANGSMITH_API_KEY", "")
os.environ["LANGCHAIN_PROJECT"] = os.getenv("LANGSMITH_PROJECT", "rag_scale_test")
os.environ["LANGCHAIN_ENDPOINT"] = os.getenv("LANGSMITH_ENDPOINT", "https://api.smith.langchain.com")

settings = Settings()
