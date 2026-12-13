conda create -n langagent python=3.11 -y

conda activate langagent

pip install -r requirements.txt

python -m playwright install chromium

playwright install
pip install pymupdf

pip install "PyJWT>=2.8" "passlib>=1.7.4" "email-validator>=2.1"

pip install streamlit requests
pip install sentence-transformers langchain-huggingface
pip install langchain-chroma==1.1.0
pip install chromadb==1.5.9  
 pip install langchain-text-splitters==1.1.3  
 pip install langgraph-checkpoint-sqlite==3.1.3  
 pip install sqlalchemy==2.0.50  
 pip install docx2txt==0.9

     pip install python-multipart==0.0.29
     pip install uvicorn==0.48.0
     pip install fastapi==0.136.3

## Run the Streamlit frontend

From the repository root, start the app with:

```powershell
python -m streamlit run Frontend\streamlit_app.py
```

## Object-oriented structure

The application uses service and domain classes for stateful behavior. Public methods are the supported operations; attributes and helper methods prefixed with `_` are implementation details, following Python's visibility convention.

- `database/Database.py` defines SQLAlchemy record mappings and module-level persistence functions; it has no database-driver/helper class. Application wrapper classes call those functions.
- `database/Database.py` defines the database `User` model, which represents an account row and provides `to_public_dict()` for safe API serialization. `Frontend/research_user.py` defines `ResearchUser`, the frontend user-action wrapper. It stores public identity fields (`id`, `email`, `name`, and `created_at`) directly; the password hash stays in the database model.
- `AuthenticationService` validates credentials and tokens through the database functions. FastAPI routes delegate to this service.
- `ResearchUser` owns user-facing login, signup, logout, query, report, upload, and workflow actions. `AuthSession` only manages Streamlit session state; `ResearchlyClient` handles HTTP transport.
- `RunCoordinator` owns active-thread tracking and reconnectable chat/resume runs. `Run` keeps its mutable event state private and exposes read-only properties and event operations to stream consumers.
- `ResearchAgentRuntime` owns graph caching and per-thread pause events. `AgentNode` represents a callable LangGraph step with its handler and dependencies.
- `QueryExpansionService` owns per-thread query-expansion state.
- `DocumentRAGService` and `AcademicRAGService` own their vector stores, embedding/reranking models, and retrieval operations.
- `AuthenticationUI` renders forms and delegates actions to `ResearchUser`.

Module-level entry points remain as thin adapters where the app, LangGraph, or existing imports rely on their current names. Pure formatting and transformation helpers remain functions because they do not own state.
