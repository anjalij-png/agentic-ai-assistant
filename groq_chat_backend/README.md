# Groq Chat Backend

A modular Python 3.12+ FastAPI backend with Groq chat completions, SQLite conversation history,
SSE streaming, function/tool calling, independent REST tool endpoints, file upload, OCR,
image generation through a separately configured image provider, and a generated OpenAPI 3.1 spec.

**Explicitly out of scope:** document question-answering/RAG, autonomous workflow builders and
workflow execution engines. There is no authentication/authorization in this development build.

## Important provider note

Groq provides LLM inference and tool calling; it is not an image-synthesis provider. The
`POST /api/v1/images/generate` endpoint therefore uses a separately configured OpenAI-compatible
image-generation API (`IMAGE_API_BASE_URL`, `IMAGE_API_KEY`, `IMAGE_MODEL`). Configure a provider
that supports the `/images/generations` endpoint. Chat still runs through Groq.

## Windows setup (PowerShell)

1. Install Python 3.12+ and Git is not required.
2. Extract the ZIP and open the `groq_chat_backend` folder in VS Code.
3. Create and activate a virtual environment:

   ```powershell
   py -3.12 -m venv .venv
   .\.venv\Scripts\Activate.ps1
   python -m pip install --upgrade pip
   pip install -e ".[dev]"
   ```
4. Copy `.env.example` to `.env` and set `GROQ_API_KEY` and optionally `GROQ_MODEL`.
5. Start the API:

   ```powershell
   uvicorn app.main:app --host 0.0.0.0 --port 8000 --reload
   ```
6. Open `http://127.0.0.1:8000/docs`, `http://127.0.0.1:8000/health`, and
   `http://127.0.0.1:8000/openapi.json`.

Set the Groq API key in `.env`; obtain it from the Groq developer console. Never commit `.env`.

## Run tests

```powershell
pytest -v
```

Tests use temporary SQLite databases and do not require Groq credentials. Live chat requires a
valid key and an available model. OCR additionally requires the Tesseract executable installed
on Windows; set `TESSERACT_CMD=C:\Program Files\Tesseract-OCR\tesseract.exe` if it is not on PATH.
The Python package alone does not install the Tesseract binary.

## VS Code built-in port forwarding

1. Keep the Uvicorn terminal running on port 8000. Use `--host 0.0.0.0` so the forwarded port
   can reach the process in remote/dev-container scenarios.
2. In VS Code open **Ports** (Terminal panel → Ports; or Command Palette → `Ports: Focus on Ports View`).
3. Select **Forward a Port**, enter `8000`, and confirm.
4. Find port 8000 in the Ports list. Use its visibility/context menu and select **Port Visibility:
   Public** when the external IBM Orchestrate service must reach it. Organization policy may
   prevent public visibility.
5. Copy the HTTPS forwarded address shown by VS Code. It is the public base URL for this running
   forwarding session. Do not guess the hostname.
6. Test `<forwarded-https-url>/health`, then `<forwarded-https-url>/openapi.json`.
7. In IBM watsonx.ai Orchestrate import the OpenAPI file from a reachable URL, using
   `<forwarded-https-url>/openapi.json` as the API definition URL. If your Orchestrate tenant
   supports uploading a local OpenAPI file instead, use `openapi.yaml` in this ZIP and set the
   server/base URL to the forwarded HTTPS URL.
8. Import selected operations as tools and test a harmless endpoint such as `GET /health`, then
   `POST /api/v1/tools/calculator/execute`.

The forwarded URL and access remain tied to the VS Code session/environment. Keep VS Code open,
the remote/local environment alive, Uvicorn running, and the forwarded port active while the
IBM agent calls the API. If the forwarding session is closed/recreated, copy the newly displayed
URL and update the Orchestrate connection/server URL.

### Port forwarding troubleshooting

- **URL expired / changed:** re-forward port 8000 and replace the base URL in Orchestrate.
- **Port unavailable:** check `Get-NetTCPConnection -LocalPort 8000` or `netstat -ano | findstr :8000`;
  stop the stale process or select another port and forward that port.
- **Cannot connect locally:** test `http://127.0.0.1:8000/health`; inspect Uvicorn terminal logs.
- **External 502/connection refused:** ensure Uvicorn is listening on `0.0.0.0`, port 8000 is
  forwarded, visibility is Public, and the VS Code environment is awake.
- **Organization blocks Public:** ask the administrator for an approved access route. Do not
  substitute a third-party tunnel without approval.
- **OpenAPI loads locally but not in Orchestrate:** test the exact forwarded `/openapi.json`
  URL in a private browser window and check tenant outbound network restrictions.

## IBM watsonx.ai Orchestrate OpenAPI import

The API is intentionally decomposed into independent operations with operation IDs, tags,
descriptions, request/response schemas and examples. The runtime schema is available at
`/openapi.json`; a portable OpenAPI YAML file is included as `openapi.yaml`.

1. Start backend and expose port 8000 with VS Code forwarding as described above.
2. Confirm `https://<VS-CODE-FORWARDED-HOST>/openapi.json` is reachable externally.
3. In IBM watsonx.ai Orchestrate open the agent/tool administration area and choose the option
   to create/import a tool from an OpenAPI specification (labels can vary by Orchestrate release).
4. Provide the forwarded `/openapi.json` URL, or upload `openapi.yaml`.
5. Set the API server/base URL to the current forwarded HTTPS URL if the import flow asks for it.
6. Review imported operations. Import only the operations needed by the agent. File upload uses
   `multipart/form-data`; tool, memory, chat and image operations use JSON.
7. Save/publish the tools in the agent environment and test each operation independently.
8. When the VS Code forwarded URL changes, update the tool's server URL/connection and retest.

No API authentication is configured in this development version. Public forwarding exposes every
endpoint, including code execution, file upload, memory, and chat, to anyone who obtains the URL.
Use only in a controlled development environment with non-sensitive data. Do not expose this build
to the public internet or production. The code execution tool starts a subprocess with a timeout,
but it is **not a secure sandbox**; a timeout is not an isolation boundary.

## API endpoints

| Method | Path | Purpose |
|---|---|---|
| GET | `/health` | Health check |
| GET | `/` | Service metadata |
| POST | `/api/v1/chat` | Groq chat + optional tool loop |
| POST | `/api/v1/chat/stream` | SSE text streaming (tool execution is on non-stream endpoint) |
| GET | `/api/v1/chat/models` | Configured model identifier |
| GET | `/api/v1/conversations` | List conversations |
| GET | `/api/v1/conversations/{conversation_id}` | Conversation history |
| DELETE | `/api/v1/conversations/{conversation_id}` | Delete conversation |
| GET | `/api/v1/tools` | List callable tools and schemas |
| POST | `/api/v1/tools/{tool_name}/execute` | Execute a tool independently |
| POST | `/api/v1/files/upload` | Upload PDF/DOCX/TXT/CSV/image |
| GET | `/api/v1/files/{file_id}/text` | Extract embedded text from document |
| POST | `/api/v1/files/{file_id}/ocr` | OCR image/PDF using Tesseract |
| POST | `/api/v1/images/generate` | Generate via configured image provider |
| GET | `/api/v1/images/generated/{filename}` | Retrieve generated PNG stored locally |
| GET | `/api/v1/memory` | List memory items |
| GET | `/api/v1/memory/{key}` | Read memory |
| PUT | `/api/v1/memory` | Create/update memory |

## Example requests

### Chat

```json
{
  "message": "What is 25 * 16?",
  "conversation_id": null,
  "temperature": 0.2,
  "max_tokens": 512,
  "use_tools": true
}
```

Example response shape (actual assistant text/model/tool output varies):

```json
{
  "conversation_id": "generated-uuid",
  "message": "25 × 16 = 400.",
  "model": "configured-groq-model",
  "tool_calls": []
}
```

### Tool

```json
POST /api/v1/tools/calculator/execute
{"arguments": {"expression": "25 * 16"}}
```

```json
{"tool": "calculator", "result": {"expression": "25 * 16", "result": 400}}
```

### Upload

Send `multipart/form-data` with field `file`; response includes `file_id`, safe generated storage path,
content type and byte count. Use the returned ID with `/text` or `/ocr`.

## Configuration reference

See `.env.example`. The API key is never returned from an endpoint. SQLite and uploaded files are
stored under `./data` by default. Back up and protect that folder if it contains sensitive data.

## OpenAPI specification

FastAPI generates the authoritative OpenAPI 3.1 document at `/openapi.json`. The checked-in
`openapi.yaml` is a portable snapshot for import workflows; regenerate it after changing routes:

```powershell
python scripts\export_openapi.py
```

## Notes and limitations

- SSE currently streams text completions only. For Groq tool calls use `/api/v1/chat`.
- Uploaded files are stored locally; this build does not index files, perform document Q&A, or
  create RAG pipelines.
- PDF embedded text extraction does not require OCR; scanned PDFs use the OCR endpoint.
- OCR requires local Tesseract installation.
- News uses Google News RSS and does not require a key; results depend on feed availability.
- Built-in memory is a simple SQLite key/value store, not an intelligent long-term memory system.
- This is a development foundation, not a production-hardened service. Add authentication,
  authorization, rate limiting, audit controls, secure sandboxing and managed storage before
  any real external deployment.
