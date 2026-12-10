from dotenv import load_dotenv
import asyncio
import os
import certifi
import tempfile
import queue
import threading
from starlette.background import BackgroundTask

load_dotenv()

os.environ["SSL_CERT_FILE"]=certifi.where()
os.environ["REQUESTS_CA_BUNDLE"]=certifi.where()
import json
import uuid #needed for threading
from pathlib import Path

import uvicorn
from fastapi import FastAPI,Request,UploadFile,File,Form
from fastapi.responses import StreamingResponse,JSONResponse,FileResponse
from fastapi.templating import Jinja2Templates
# this is for verification that where the message is from (filtering)
from langchain_core.messages import (HumanMessage,AIMessage,AIMessageChunk,ToolMessage)
#now import your agent
from Agent import get_agent

#from database import functionlities
from Database import (init_db,save_chat_message,get_chat_history,create_or_update_conversation,list_conversations)
# import rag and its functionlaities
from Rag import add_document_to_rag
from query_expansion import (
    set_current_thread_id,
    reset_query_expansion_count
)


#setup
app=FastAPI()
templates=Jinja2Templates(directory="Templates")
Path("uploads").mkdir(exist_ok=True)
Path("data").mkdir(exist_ok=True)

# initialize db
init_db()

#create default route
#async because i want parallel execution
@app.get("/")
async def home(request:Request):
    return templates.TemplateResponse(
        request=request,
        name="index.html",
        context={}
    )

#fetch all threads route
@app.get("/conversations")
async def conversations():
    items=list_conversations()
    return{
        "conversations":[
            {
                "thread_id": item.thread_id,
                "title": item.title,
                "created_at":item.created_at.isoformat(),
                "updated_at":item.updated_at.isoformat(),
            }
            for item in items
        ]
    } 

#fetch a thread conversation route
@app.get("/history/{thread_id}")
async def history(thread_id:str):
    messages=get_chat_history(thread_id)
    return {
        "messages":[
            {
             "role":msg.role,
             "content":msg.content
            }
           for msg in messages
    
        ]
    }   

#when user is uploading a document route
@app.post("/upload")
async def upload_document(
    file:UploadFile=File(...),
    thread_id:str=Form(...)
):
    try:
        allowed_extensions=[".pdf",".docx",".txt",".md",".py",".csv"]
        filename=file.filename or "uploaded_file"
        suffix=Path(filename).suffix.lower()
        if suffix not in allowed_extensions:
            return JSONResponse(
                {"success":False,
                "message":"unsupported file type upload pdf,docx,txt,md,py or csv"
                },
            status_code=400
            )    
        file_id=str(uuid.uuid4())
        safe_filename=filename.replace(" ","_")
        file_path=f"uploads/{file_id}_{safe_filename}"
        with open(file_path,"wb")as f:
            f.write(await file.read())
        create_or_update_conversation(thread_id,"Uploaded document")
        result=add_document_to_rag(
            file_path=file_path,
            thread_id=thread_id
        )    
        return JSONResponse(
             {
            "success":True,
             "message":f"Uploaded{result['filename']} and created chunks. "
             },
         )   
    except Exception as e:
        return JSONResponse(
             {
            "success":False,
             "message": str(e)
             },
             status_code=500
         )   







# utility functions 
# we need them because when we call any tool it gives us the raw response which we cant directly show on frontend we will have to do the filter operation


def sse_data(payload:dict)->str:
    return f"data:{json.dumps(payload,ensure_ascii=False)}\n\n"

def should_stream_chunk(chunk,metadata)->bool:
    """
    this prevents raw tool/search/RAG JSON from appearing in the frontend
    we only stream normal AI text chunks.
    we do NOT stream:
    -ToolMessage
    -messages from tool nodes
    -raw tool outputs
    """
    metadata=metadata or{}
    node_name = str(metadata.get("langgraph_node", "")).lower()
    if "tool" in node_name:
        return False
    if isinstance(chunk,ToolMessage):
        return False
    if getattr(chunk,"tool_calls",None):
        return False
    additional_kwargs=getattr(chunk,"additional_kwargs",{})or {}
    if additional_kwargs.get("tool_calls"):
        return False
    return True


def extract_text_from_chunk(chunk)->str:
    content=getattr(chunk,"content","")
    if not content:
        return""
    if isinstance(content,str):
        return content
    if isinstance(content,list):
        text_parts=[]
        for item in content:
            if isinstance(item,str):
                text_parts.append(item)
            elif isinstance(item,dict):
                if item.get("type")=="text" and isinstance(item.get("text"),str):
                    text_parts.append(item["text"])
                elif isinstance(item.get("text"),str):
                    text_parts.append(item["text"])
                elif isinstance(item.get("content"), str):
                    text_parts.append(item["content"])
        return"".join(text_parts)
    return ""




# when user want to get geenral response so we hit the chat route for streaming responses
@app.post("/chat/stream")
async def chat_stream(request:Request):
    try:
        data=await request.json()
    except Exception:
        return JSONResponse(
            {"error":"invalid json body"},
                status_code=400
            
        )   
    user_message=data.get("message","")
    thread_id=data.get("thread_id","default")
    selected_model=data.get("model","gemini-3.5-flash-lite")
    if not user_message.strip():
        return  JSONResponse(
            {"error":"message is required"},
                status_code=400
        )   
    agent=get_agent(selected_model)
    create_or_update_conversation(thread_id,user_message)
    save_chat_message(thread_id,"user",user_message)
    set_current_thread_id(thread_id)
    config={
        "configurable":{
            "thread_id":thread_id
        }
    }

    async def event_generator():
        final_answer: str = ""
        events = queue.Queue()

        def run_agent():
            try:
                inputs = {
                    "messages": [
                        HumanMessage(content=user_message)
                    ]
                }

                for chunk, metadata in agent.stream(
                    inputs,
                    config=config,
                    stream_mode="messages",
                ):
                    events.put(("chunk", (chunk, metadata)))

            except Exception as e:
                events.put(("error", str(e)))

            finally:
                events.put(("done", None))

        try:
            threading.Thread(
                target=run_agent,
                daemon=True
            ).start()

            while True:
                try:
                    event_type, data = await asyncio.to_thread(
                        events.get,
                        True,
                        10
                    )

                    if event_type == "done":
                        break

                    if event_type == "error":
                        yield sse_data({"error": data})
                        break

                    chunk, metadata = data

                    if not should_stream_chunk(chunk, metadata):
                        continue

                    token = extract_text_from_chunk(chunk)

                    if token:
                        final_answer += token
                        yield sse_data({"token": token})

                except queue.Empty:
                    # Keep the connection alive during processing
                    yield sse_data({"status": "Processing..."})

            if final_answer.strip():
                save_chat_message(
                    thread_id,
                    "assistant",
                    final_answer
                )

            yield sse_data({"done": True})

        except Exception as e:
            yield sse_data({"error": str(e)})
            yield sse_data({"done": True})

    return StreamingResponse(
        event_generator(),
        media_type="text/event-stream",
        headers={
            "Cache-control": "no-cache",
            "Connection": "keep-alive",
            "X-Accel-Buffering": "no"
        }
    )



#user when user wants to download report
@app.post("/export-report")
async def download_report(request: Request):

    data = await request.json()

    thread_id = data.get("thread_id", "default")
    file_format = data.get("file_format", "md").lower().strip()
    selected_model = data.get("model", "gemini-3.5-flash-lite")

    if file_format not in ["md", "latex"]:
        return JSONResponse(
            {"error": "Choose md or latex format."},
            status_code=400
        )

    try:
        agent = get_agent(selected_model)

        set_current_thread_id(thread_id)

        config = {
            "configurable": {
                "thread_id": thread_id
            }
        }

        export_request = HumanMessage(
            content=(
                "The user pressed the Download Report button. "
                "Export the complete previously generated research report. "
                f"The requested format is {file_format}. "
                "Use the export_research_report tool. "
                "Do not generate a new report."
            )
        )

        result = agent.invoke(
            {"messages": [export_request]},
            config=config
        )

        # Find the result returned by the export tool.
        export_result = None

        for message in reversed(result["messages"]):
            if (
                isinstance(message, ToolMessage)
                and message.name == "export_research_report"
            ):
                export_result = message.content
                break

        if not export_result:
            return JSONResponse(
                {"error": "The agent did not return an export result."},
                status_code=500
            )

        # Convert the tool result into a dictionary if necessary.
        if isinstance(export_result, str):
                export_result = json.loads(export_result)

        if not isinstance(export_result, dict):
                raise ValueError("Invalid export result returned by agent.")

        report_content = export_result.get("report_content")
        file_format = export_result.get("file_format")

        if not isinstance(report_content, str):
                raise ValueError("Report content is missing or invalid.")

        if not isinstance(file_format, str):
                raise ValueError("File format is missing or invalid.")

        extension = "md" if file_format == "md" else "tex"

        # Create the temporary file outside your project directory.
        file_descriptor, file_path = tempfile.mkstemp(
            suffix=f".{extension}"
        )
        os.close(file_descriptor)

        Path(file_path).write_text(
            report_content,
            encoding="utf-8"
        )

        return FileResponse(
            path=file_path,
            filename=f"research_report.{extension}",
            media_type="text/plain",
            background=BackgroundTask(os.remove, file_path)
        )

    except Exception as e:
        return JSONResponse(
            {"error": str(e)},
            status_code=500
        )
# render it 
if __name__=="__main__":
    host=os.getenv("APP_HOST","127.0.0.1")
    port=int(os.getenv("APP_PORT","8000"))
    # because your filename is app you do app:app intead of main:app
    #while the other app is the object 
    uvicorn.run(
            "app:app",
            host=host,
            port=port,
            reload=True
        )
