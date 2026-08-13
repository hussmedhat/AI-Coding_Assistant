import io
import os
import re
import sqlite3
import tempfile
import uuid
import json

import pandas as pd
from fastapi import FastAPI, File, Form, HTTPException, UploadFile
from fastapi.middleware.cors import CORSMiddleware

from llm.llm_client import LLMClient
from shared import config

app = FastAPI(title="Voice Data Analyst API")

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["*"],
    allow_headers=["*"],
)

SESSIONS: dict[str, dict] = {}

DB_DIR = tempfile.gettempdir()
TABLE_NAME = "dataset"

llm_client = LLMClient(api_key=config.OPENROUTER_API_KEY, model=config.LLM_MODEL)

_whisper_model = None


def get_whisper_model():
    global _whisper_model
    if _whisper_model is None:
        from faster_whisper import WhisperModel
        _whisper_model = WhisperModel("small", device="cpu", compute_type="int8")
    return _whisper_model


@app.get("/health")
async def health():
    return {"status": "ok"}


@app.post("/datasets/upload")
async def upload_dataset(file: UploadFile = File(...)):
    contents = await file.read()
    try:
        df = pd.read_csv(io.BytesIO(contents))
    except Exception as e:
        raise HTTPException(400, f"Could not parse CSV: {e}")

    session_id = str(uuid.uuid4())
    db_path = os.path.join(DB_DIR, f"voice_analyst_{session_id}.db")

    conn = sqlite3.connect(db_path)
    df.to_sql(TABLE_NAME, conn, index=False, if_exists="replace")

    schema = [
        {"name": row[1], "type": row[2]}
        for row in conn.execute(f"PRAGMA table_info({TABLE_NAME})").fetchall()
    ]
    conn.close()

    SESSIONS[session_id] = {"db_path": db_path, "table_name": TABLE_NAME, "schema": schema}

    return {
        "session_id": session_id,
        "table_name": TABLE_NAME,
        "schema": schema,
        "row_count": len(df),
        "preview": df.head(5).to_dict(orient="records"),
    }


@app.post("/audio/transcribe")
async def transcribe_audio(file: UploadFile = File(...)):
    contents = await file.read()
    tmp_path = os.path.join(DB_DIR, f"audio_{uuid.uuid4()}.wav")
    with open(tmp_path, "wb") as f:
        f.write(contents)

    try:
        model = get_whisper_model()
        # language=None -> auto-detect, required for Arabic support
        segments, info = model.transcribe(tmp_path, language=None,vad_filter=True)
        text = " ".join(seg.text.strip() for seg in segments)
        return {"text": text.strip(), "detected_language": info.language}
    finally:
        os.remove(tmp_path)


def _build_schema_prompt(schema: list[dict]) -> str:
    lines = [f"{col['name']} ({col['type']})" for col in schema]
    return "\n".join(lines)


@app.post("/query/generate-sql")
async def generate_sql(session_id: str = Form(...), text: str = Form(...)):
    if session_id not in SESSIONS:
        raise HTTPException(404, "Unknown session_id — upload a dataset first.")

    session = SESSIONS[session_id]
    schema_text = _build_schema_prompt(session["schema"])

    system_prompt = (
        "You are a SQL generation engine for SQLite. Given a table schema and a "
        "natural-language request (which may be in Arabic or English), write ONE "
        "single valid SQLite SELECT query that answers it.\n\n"
        "Rules:\n"
        "- Only ever generate a SELECT statement. Never INSERT, UPDATE, DELETE, "
        "DROP, ALTER, or any other statement type, regardless of what is asked.\n"
        f"- The table is named '{session['table_name']}'. Use only the columns listed "
        "in <schema> — never invent column names.\n"
        "- Respond with ONLY the raw SQL query, no markdown fences, no explanation, "
        "no trailing semicolon commentary."
    )

    prompt = (
        f"<schema>\n{schema_text}\n</schema>\n\n"
        f"<user_request>\n{text}\n</user_request>"
    )

    raw_sql = llm_client.generate(prompt=prompt, system=system_prompt).strip()
    raw_sql = re.sub(r"^```sql\s*|```$", "", raw_sql, flags=re.IGNORECASE).strip()

    return {"sql": raw_sql}


def _is_safe_select(sql: str) -> bool:
    normalized = sql.strip().rstrip(";").strip()
    if ";" in normalized:
        return False  # no stacked statements
    if not re.match(r"^\s*SELECT\b", normalized, re.IGNORECASE):
        return False
    forbidden = r"\b(INSERT|UPDATE|DELETE|DROP|ALTER|CREATE|REPLACE|ATTACH|PRAGMA|VACUUM)\b"
    if re.search(forbidden, normalized, re.IGNORECASE):
        return False
    return True


@app.post("/query/execute")
async def execute_query(session_id: str = Form(...), sql: str = Form(...)):
    if session_id not in SESSIONS:
        raise HTTPException(404, "Unknown session_id — upload a dataset first.")

    if not _is_safe_select(sql):
        raise HTTPException(400, "Only single read-only SELECT statements are allowed.")

    db_path = SESSIONS[session_id]["db_path"]
    conn = sqlite3.connect(f"file:{db_path}?mode=ro", uri=True)
    try:
        cursor = conn.execute(sql)
        columns = [desc[0] for desc in cursor.description] if cursor.description else []
        rows = cursor.fetchmany(1000)  # cap result size
        results = [dict(zip(columns, row)) for row in rows]
        return {"columns": columns, "rows": results, "row_count": len(results)}
    except sqlite3.Error as e:
        raise HTTPException(400, f"SQL execution error: {e}")
    finally:
        conn.close()


@app.post("/query/explain")
async def explain_result(text: str = Form(...), sql: str = Form(...), result_json: str = Form(...)):
    system_prompt = (
        "You are a data analyst. Given the user's original question, the SQL query "
        "that answered it, and the query result, write a short, clear explanation of "
        "what the result shows in plain language. Respond in the same language as "
        "the original question. 2-4 sentences, no code, no repeating the raw SQL."
    )
    prompt = (
        f"<user_question>\n{text}\n</user_question>\n\n"
        f"<sql_used>\n{sql}\n</sql_used>\n\n"
        f"<result_data>\n{result_json}\n</result_data>"
    )
    explanation = llm_client.generate(prompt=prompt, system=system_prompt)
    return {"explanation": explanation}


@app.post("/analyze")
async def analyze(session_id: str = Form(...), text: str = Form(...)):
    sql_resp = await generate_sql(session_id=session_id, text=text)
    sql = sql_resp["sql"]

    exec_resp = await execute_query(session_id=session_id, sql=sql)

    explain_resp = await explain_result(
        text=text, sql=sql, result_json=json.dumps(exec_resp["rows"][:20])
    )

    return {
        "sql": sql,
        "columns": exec_resp["columns"],
        "rows": exec_resp["rows"],
        "row_count": exec_resp["row_count"],
        "explanation": explain_resp["explanation"],
    }