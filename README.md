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
