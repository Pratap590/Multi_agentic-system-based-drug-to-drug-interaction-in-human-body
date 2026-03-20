"""
FastAPI backend for the Clinical AI Assistant.
"""

from __future__ import annotations

import asyncio
import json
import logging
import uuid
from datetime import datetime
from pathlib import Path
from threading import Lock
from typing import Any, Callable, Dict, List, Optional

from fastapi import FastAPI, HTTPException, WebSocket, WebSocketDisconnect
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import HTMLResponse, StreamingResponse
from pydantic import BaseModel, Field

from agents_implementation import AgentOrchestrator
from analytics_repository import AnalyticsRepository
from audit_repository import AuditRepository
from inbox_repository import InboxRepository
from config_deployment import EncryptionManager, settings
from tools_implementation import FHIRClient, PHIDetector, SafetyValidator, VectorSearch

logger = logging.getLogger("clinical-ai-backend")
logging.basicConfig(level=logging.INFO)


# ==================== INITIALIZATION ====================


app = FastAPI(
    title=settings.APP_NAME,
    description="HIPAA-conscious real-time clinical documentation assistant",
    version=settings.APP_VERSION,
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"], 
    allow_headers=["*"],
)

fhir_client = FHIRClient(base_url=settings.FHIR_BASE_URL, api_key=settings.FHIR_API_KEY)
vector_search = VectorSearch(
    index_name=settings.VECTOR_INDEX_NAME, use_faiss=settings.USE_FAISS
)
phi_detector = PHIDetector()
safety_validator = SafetyValidator()
encryption_manager = EncryptionManager(settings.ENCRYPTION_KEY)
agent_orchestrator = AgentOrchestrator()
inbox_repository = InboxRepository()
analytics_repository = AnalyticsRepository()
audit_repository = AuditRepository()


class ClinicalMessage(BaseModel):
    message_id: str = Field(default_factory=lambda: str(uuid.uuid4()))
    patient_id: str
    message_type: str = "patient_message"
    content: str
    priority: Optional[str] = "routine"
    metadata: Dict[str, Any] = Field(default_factory=dict)
    timestamp: datetime = Field(default_factory=datetime.utcnow)


class ProcessingResponse(BaseModel):
    request_id: str
    status: str
    classification: Dict[str, Any]
    summary: str
    recommendations: List[str]
    draft_response: str
    clinical_note: str
    safety_check: Dict[str, Any]
    guidelines: List[Dict[str, Any]]
    decision_evidence: Optional[Dict[str, Any]] = None
    audit_log_id: str
    processing_time_ms: float
    lab_summary: Optional[Dict[str, Any]] = None


class StreamEvent(BaseModel):
    event: str
    agent: str
    data: Dict[str, Any]
    timestamp: datetime = Field(default_factory=datetime.utcnow)


class InboxCreateRequest(BaseModel):
    patient_id: str
    message_type: str = "patient_message"
    content: str
    priority: str = "routine"
    metadata: Dict[str, Any] = Field(default_factory=dict)
    message_id: Optional[str] = None


class ClaimRequest(BaseModel):
    user: str = Field(..., description="User or agent claiming the task")


class ManualTimeRequest(BaseModel):
    manual_time_ms: float = Field(..., description="Manual follow-up time in milliseconds")


class FeedbackRequest(BaseModel):
    score: int = Field(ge=1, le=5)
    note: Optional[str] = None


class SyncRequest(BaseModel):
    patient_id: str
    message_type: str = "lab_result"
    limit: int = 5


class SendDraftRequest(BaseModel):
    message: Optional[str] = None


class ConnectionManager:
    def __init__(self):
        self.active_connections: List[WebSocket] = []

    async def connect(self, websocket: WebSocket):
        await websocket.accept()
        self.active_connections.append(websocket)

    def disconnect(self, websocket: WebSocket):
        if websocket in self.active_connections:
            self.active_connections.remove(websocket)

    async def broadcast(self, message: Dict[str, Any]):
        failures: List[WebSocket] = []
        for connection in self.active_connections:
            try:
                await connection.send_json(message)
            except Exception:
                failures.append(connection)
        for connection in failures:
            self.disconnect(connection)


manager = ConnectionManager()


# ==================== METRICS ====================


metrics_lock = Lock()
metrics: Dict[str, Any] = {
    "total_processed": 0,
    "aggregate_processing_time_ms": 0.0,
    "safety_checks_passed": 0,
}

UI_TEMPLATE_PATH = Path(__file__).with_name("frontend_ui.html")

UI_TEMPLATE = """
<!DOCTYPE html>
<html lang="en">
<head>
  <meta charset="UTF-8" />
  <meta name="viewport" content="width=device-width, initial-scale=1.0" />
  <title>Clinical AI Assistant</title>
  <style>
    body {
      font-family: 'Segoe UI', sans-serif;
      background: #f0f4ff;
      color: #111827;
      margin: 0;
      padding: 0;
    }
    header {
      background: linear-gradient(120deg,#2563eb,#7c3aed);
      color: #fff;
      padding: 24px;
    }
    header h1 { margin: 0 0 8px; }
    main {
      max-width: 1200px;
      margin: 0 auto;
      padding: 24px;
      display: grid;
      grid-template-columns: 1fr 1fr;
      gap: 24px;
    }
    @media (max-width: 900px) {
      main { grid-template-columns: 1fr; }
    }
    section {
      background: #fff;
      border-radius: 16px;
      box-shadow: 0 10px 30px rgba(15,23,42,0.1);
      padding: 24px;
    }
    label {
      font-weight: 600;
      display: block;
      margin-top: 16px;
    }
    input, select, textarea {
      width: 100%;
      padding: 10px 12px;
      border-radius: 10px;
      border: 1px solid #cbd5f5;
      margin-top: 6px;
      font-size: 15px;
    }
    textarea { min-height: 140px; resize: vertical; }
    button {
      margin-top: 20px;
      background: #2563eb;
      color: #fff;
      border: none;
      padding: 12px 20px;
      border-radius: 10px;
      font-size: 16px;
      cursor: pointer;
    }
    button:disabled { opacity: 0.6; cursor: not-allowed; }
    .output-block {
      margin-top: 16px;
      padding: 12px;
      border-radius: 10px;
      background: #f8fafc;
      border: 1px solid #e2e8f0;
      white-space: pre-wrap;
    }
    .status {
      font-size: 14px;
      color: #64748b;
    }
    .metrics-grid {
      display: grid;
      grid-template-columns: repeat(auto-fit, minmax(160px, 1fr));
      gap: 12px;
      margin: 24px;
    }
    .metric-card {
      background: #fff;
      border-radius: 12px;
      padding: 16px;
      box-shadow: 0 6px 18px rgba(15,23,42,0.08);
    }
    .metric-card .label {
      font-size: 13px;
      color: #64748b;
      margin-bottom: 4px;
    }
    .metric-card .value {
      font-size: 26px;
      font-weight: 700;
      color: #111827;
    }
    .inbox-list {
      display: flex;
      flex-direction: column;
      gap: 12px;
      max-height: 360px;
      overflow-y: auto;
    }
    .inbox-item {
      border: 1px solid #e2e8f0;
      border-radius: 12px;
      padding: 12px;
      background: #f8fafc;
    }
    .inbox-item h4 {
      margin: 0 0 6px;
      font-size: 15px;
    }
    .badge {
      display: inline-flex;
      padding: 2px 8px;
      border-radius: 999px;
      font-size: 12px;
      margin-left: 6px;
    }
    .badge.urgent { background: #fee2e2; color: #b91c1c; }
    .badge.routine { background: #dbeafe; color: #1d4ed8; }
    .badge.processing { background: #fef3c7; color: #92400e; }
    .badge.completed { background: #dcfce7; color: #166534; }
    .badge.pending { background: #ede9fe; color: #5b21b6; }
  </style>
</head>
<body>
  <header>
    <h1>Clinical AI Assistant</h1>
    <div style="display:flex;align-items:center;gap:12px;flex-wrap:wrap;">
      <p class="status">Real-time HIPAA-aware multi-agent processing</p>
      <button class="btn" style="background:#0ea5e9;" onclick="syncFromFhir()">Sync From FHIR</button>
    </div>
  </header>
  <div class="metrics-grid" id="metricsGrid">
    <div class="metric-card">
      <div class="label">Cases Processed</div>
      <div class="value" id="metricCases">0</div>
    </div>
    <div class="metric-card">
      <div class="label">Avg AI Processing</div>
      <div class="value" id="metricProcessing">0 ms</div>
    </div>
    <div class="metric-card">
      <div class="label">Avg Manual Baseline</div>
      <div class="value" id="metricManual">--</div>
    </div>
    <div class="metric-card">
      <div class="label">Avg Time Saved</div>
      <div class="value" id="metricSavings">--</div>
    </div>
    <div class="metric-card">
      <div class="label">Feedback Score</div>
      <div class="value" id="metricFeedback">--</div>
    </div>
  </div>
  <main>
    <section>
      <h2>Submit Clinical Message</h2>
      <form id="messageForm">
        <label>Patient ID
          <input type="text" id="patientId" value="PT-10001" required />
        </label>
        <label>Message Type
          <select id="messageType">
            <option value="patient_message">Patient Message</option>
            <option value="lab_result">Lab Result</option>
            <option value="clinical_task">Clinical Task</option>
          </select>
        </label>
        <label>Priority
          <select id="priority">
            <option value="routine">Routine</option>
            <option value="urgent">Urgent</option>
            <option value="administrative">Administrative</option>
          </select>
        </label>
        <label>Message Content
          <textarea id="content" placeholder="Describe symptoms, vitals, questions..." required>Hi, I've noticed intermittent chest tightness with dizziness since last night...</textarea>
        </label>
        <button type="submit" id="submitBtn">Process Message</button>
        <div id="status" class="status"></div>
      </form>
    </section>
    <section>
      <h2>In-Basket Queue</h2>
      <div class="inbox-list" id="inboxList">
        <div class="status">Loading inbox...</div>
      </div>
    </section>
    <section>
      <h2>Processing Output</h2>
      <div class="output-block" id="classification">Classification will appear here.</div>
      <div class="output-block" id="summary">Clinical summary will appear here.</div>
      <div class="output-block" id="labSummary">Lab summary will appear here (for lab results).</div>
      <div class="output-block" id="labOrders">Lab order status will appear here.</div>
      <div class="output-block" id="recommendations">Recommendations appear here.</div>
      <div class="output-block" id="draftResponse">Draft response will appear here.</div>
      <div class="output-block" id="safety">Safety report will appear here.</div>
    </section>
  </main>
  <script>
    const form = document.getElementById('messageForm');
    const statusEl = document.getElementById('status');
    const btn = document.getElementById('submitBtn');
    const inboxList = document.getElementById('inboxList');
    const INBOX_REFRESH_MS = 15000;

    form.addEventListener('submit', async (event) => {
      event.preventDefault();
      btn.disabled = true;
      statusEl.textContent = 'Processing...';
      updateOutputPlaceholders();

      const payload = {
        patient_id: document.getElementById('patientId').value,
        message_type: document.getElementById('messageType').value,
        priority: document.getElementById('priority').value,
        content: document.getElementById('content').value
      };

      try {
        const response = await fetch('/api/v1/process', {
          method: 'POST',
          headers: { 'Content-Type': 'application/json' },
          body: JSON.stringify(payload)
        });

        if (!response.ok) {
          throw new Error(`API error ${response.status}`);
        }

        const result = await response.json();
        displayResults(result);
        statusEl.textContent = `Completed in ${result.processing_time_ms.toFixed(0)} ms (audit ${result.audit_log_id})`;
        refreshInbox();
        refreshMetrics();
      } catch (error) {
        console.error(error);
        statusEl.textContent = 'Processing failed: ' + error.message;
      } finally {
        btn.disabled = false;
      }
    });

    function updateOutputPlaceholders() {
      document.getElementById('classification').textContent = 'Running intake agent...';
      document.getElementById('summary').textContent = 'Awaiting summarizer output...';
      document.getElementById('labSummary').textContent = 'Lab summary will appear for lab messages.';
      document.getElementById('labOrders').textContent = 'Lab order status will appear here.';
      document.getElementById('recommendations').textContent = 'Decision agent is working...';
      document.getElementById('draftResponse').textContent = 'Draft agent preparing response...';
      document.getElementById('safety').textContent = 'Safety agent validating...';
    }

    function displayResults(result) {
      document.getElementById('classification').textContent =
        JSON.stringify(result.classification, null, 2);
      document.getElementById('summary').textContent = result.summary || 'No summary generated';
      document.getElementById('labSummary').textContent =
        result.lab_summary
          ? JSON.stringify(result.lab_summary, null, 2)
          : 'No lab summary generated for this message.';
      document.getElementById('labOrders').textContent =
        result.lab_summary && result.lab_summary.order_statuses
          ? result.lab_summary.order_statuses.map((order) => `${order.code || 'Order'} - ${order.status || 'unknown'}${order.priority ? ' (' + order.priority + ')' : ''}${order.action_needed ? ' :: ' + order.action_needed : ''}`).join('\n')
          : 'No outstanding lab orders found.';
      document.getElementById('recommendations').textContent =
        (result.recommendations || []).join('\\n');
      if (result.decision_evidence) {
        document.getElementById('recommendations').textContent += '\n\nEvidence:' +
          '\nCitations: ' + JSON.stringify(result.decision_evidence.citations || [], null, 2) +
          '\nMedication Checks: ' + JSON.stringify(result.decision_evidence.medication_checks || [], null, 2);
      }
      document.getElementById('draftResponse').textContent = result.draft_response || 'No draft';
      document.getElementById('safety').textContent =
        JSON.stringify(result.safety_check, null, 2);
    }

    async function refreshInbox() {
      try {
        const res = await fetch('/api/v1/inbox');
        if (!res.ok) throw new Error('Failed to fetch inbox');
        const data = await res.json();
        renderInbox(data.items || []);
      } catch (error) {
        inboxList.innerHTML = `<div class="status">Inbox unavailable: ${error.message}</div>`;
      }
    }

    function renderInbox(items) {
      if (!items.length) {
        inboxList.innerHTML = '<div class="status">No messages in queue.</div>';
        return;
      }
      inboxList.innerHTML = items.slice(0, 6).map((item) => {
        const content = item.content || '';
        const badgeClass = (item.status || 'pending').toLowerCase();
        const priority = (item.priority || 'routine').toLowerCase();
        return `
          <div class="inbox-item">
            <h4>${item.patient_id}
              <span class="badge ${badgeClass}">${item.status || 'pending'}</span>
              <span class="badge ${priority}">${item.priority || 'Routine'}</span>
            </h4>
            <div style="font-size:13px;color:#475569;">${item.message_type}</div>
            <div style="margin-top:6px;">${content.substring(0,120)}...</div>
            <div class="status">Updated ${new Date(item.updated_at).toLocaleString()}</div>
            <button class="btn" style="margin-top:8px;padding:8px 12px;font-size:13px;" onclick="logManualTime('${item.message_id}')">Log Manual Time</button>
            <button class="btn" style="margin-top:8px;padding:8px 12px;font-size:13px;background:#10b981" onclick="promptFeedback('${item.message_id}')">Feedback</button>
            <button class="btn" style="margin-top:8px;padding:8px 12px;font-size:13px;background:#059669" onclick="sendDraft('${item.message_id}')">Send to FHIR</button>
          </div>
        `;
      }).join('');
    }

    refreshInbox();
    refreshMetrics();
    setInterval(refreshInbox, INBOX_REFRESH_MS);
    setInterval(refreshMetrics, 30000);

    async function refreshMetrics() {
      try {
        const res = await fetch('/api/v1/analytics/summary');
        if (!res.ok) throw new Error('Failed to fetch metrics');
        const data = await res.json();
        renderMetrics(data);
      } catch (error) {
        console.error('Metrics unavailable', error);
      }
    }

    function renderMetrics(summary) {
      document.getElementById('metricCases').textContent = summary.total_cases || 0;
      document.getElementById('metricProcessing').textContent =
        summary.avg_processing_ms ? Math.round(summary.avg_processing_ms) + ' ms' : '--';
      document.getElementById('metricManual').textContent =
        summary.avg_manual_ms ? Math.round(summary.avg_manual_ms) + ' ms' : '--';
      document.getElementById('metricSavings').textContent =
        summary.avg_time_saved_percent ? summary.avg_time_saved_percent.toFixed(1) + '%' : '--';
      document.getElementById('metricFeedback').textContent =
        summary.avg_feedback ? summary.avg_feedback.toFixed(2) : '--';
    }

    async function logManualTime(messageId) {
      const requestId = prompt('Enter request ID linked to this message:');
      if (!requestId) return;
      const minutes = prompt('How many minutes did manual follow-up take?');
      if (!minutes) return;
      const ms = parseFloat(minutes) * 60000;
      try {
        await fetch(`/api/v1/analytics/${requestId}/manual-time`, {
          method: 'POST',
          headers: { 'Content-Type': 'application/json' },
          body: JSON.stringify({ manual_time_ms: ms }),
        });
        alert('Manual time logged');
        refreshMetrics();
      } catch (error) {
        alert('Failed to log manual time: ' + error.message);
      }
    }

    async function promptFeedback(messageId) {
      const requestId = prompt('Enter request ID linked to this message:');
      if (!requestId) return;
      const score = prompt('Rate usefulness (1-5):');
      if (!score) return;
      const note = prompt('Optional feedback note');
      try {
        await fetch(`/api/v1/analytics/${requestId}/feedback`, {
          method: 'POST',
          headers: { 'Content-Type': 'application/json' },
          body: JSON.stringify({ score: parseInt(score, 10), note }),
        });
        alert('Feedback logged');
        refreshMetrics();
      } catch (error) {
        alert('Failed to log feedback: ' + error.message);
      }
    }

    async function sendDraft(messageId) {
      try {
        const customMessage = prompt('Override draft before sending? Leave blank to use the latest draft.');
        const res = await fetch(`/api/v1/inbox/${messageId}/send`, {
          method: 'POST',
          headers: { 'Content-Type': 'application/json' },
          body: JSON.stringify({ message: customMessage || null })
        });
        if (!res.ok) throw new Error('Send failed');
        alert('Draft sent to FHIR/communication log');
        refreshInbox();
      } catch (error) {
        alert('Unable to send draft: ' + error.message);
      }
    }

    async function syncFromFhir() {
      const patientId = prompt('Enter patient ID to sync from FHIR:');
      if (!patientId) return;
      try {
        const res = await fetch('/api/v1/inbox/sync', {
          method: 'POST',
          headers: { 'Content-Type': 'application/json' },
          body: JSON.stringify({ patient_id: patientId, message_type: 'lab_result', limit: 5 })
        });
        if (!res.ok) throw new Error('Sync failed');
        const data = await res.json();
        alert(`Imported ${data.imported.length} items from FHIR`);
        refreshInbox();
      } catch (error) {
        alert('FHIR sync failed: ' + error.message);
      }
    }
  </script>
</body>
</html>
"""

def update_metrics(processing_time_ms: float, safety_passed: bool) -> None:
    with metrics_lock:
        metrics["total_processed"] += 1
        metrics["aggregate_processing_time_ms"] += processing_time_ms
        if safety_passed:
            metrics["safety_checks_passed"] += 1


def update_inbox_status(
    message: ClinicalMessage,
    status: str,
    summary: Optional[str] = None,
    draft: Optional[str] = None,
) -> None:
    payload = json.loads(message.model_dump_json())
    if status == "completed":
        inbox_repository.mark_completed(message.message_id, summary, draft)
    elif status == "processing":
        inbox_repository.upsert_message(payload, status="processing")
    else:
        inbox_repository.upsert_message(payload, status=status)


def create_audit_log_entry(
    message_payload: Dict[str, Any],
    classification: Dict[str, Any],
    safety_report: Dict[str, Any],
    audit_summary: Dict[str, Any],
    request_id: str,
) -> str:
    log_entry = {
        "timestamp": datetime.utcnow().isoformat(),
        "message": message_payload,
        "classification": classification,
        "safety": safety_report,
        "summary": audit_summary,
    }
    serialized = json.dumps(log_entry, default=str)
    encrypted = encryption_manager.encrypt(serialized)
    audit_id = f"audit_{uuid.uuid4().hex}"
    audit_repository.save(
        audit_id=audit_id,
        request_id=request_id,
        patient_id=message_payload.get("patient_id", "unknown"),
        payload={"encrypted": encrypted},
    )
    return audit_id


# ==================== PIPELINE ====================


def run_pipeline_sync(
    message: ClinicalMessage,
    request_id: str,
    progress_callback: Optional[Callable[[Dict[str, Any]], None]] = None,
) -> Dict[str, Any]:
    start_time = datetime.utcnow()

    def emit(agent: str, status: str, data: Optional[Dict[str, Any]] = None) -> None:
        if not progress_callback:
            return
        progress_callback(
            {
                "event": "agent_update",
                "agent": agent,
                "status": status,
                "data": data or {},
                "timestamp": datetime.utcnow().isoformat(),
            }
        )

    message_payload: Dict[str, Any] = json.loads(message.model_dump_json())

    # Intake
    classification = agent_orchestrator.run_intake(message_payload)
    emit("intake", "completed", {"classification": classification})

    # Gather context from FHIR for downstream agents
    patient_context = fhir_client.get_patient_history(message.patient_id)

    # Summarizer
    summarizer_output = agent_orchestrator.run_summarizer(
        patient_context, classification, message_payload
    )
    summary_text = summarizer_output.get("summary_text", "")
    emit("summarizer", "completed", {"summary": summary_text})

    lab_summary = None
    if message.message_type == "lab_result":
        lab_summary = agent_orchestrator.run_lab_summary(
            patient_context,
            patient_context.get("recent_labs", []),
            patient_context.get("diagnostic_reports", []),
            patient_context.get("lab_orders", []),
        )
        emit("labs", "completed", {"lab_summary": lab_summary})

    # Decision support
    guidelines = vector_search.search(message.content, top_k=5)
    decision_output = agent_orchestrator.run_decision(
        patient_context, summarizer_output, guidelines
    )
    recommendations = decision_output.get("recommendations", [])
    citations = decision_output.get("citations", [])
    med_checks = decision_output.get("medication_checks", [])
    emit("decision", "completed", {"recommendations": recommendations})

    # Drafting
    draft_output = agent_orchestrator.run_draft(
        patient_context, summarizer_output, recommendations
    )
    draft_response = draft_output.get("patient_response", "")
    clinical_note = draft_output.get("clinical_note", "")
    emit("draft", "completed", {"draft_response": draft_response})

    # Safety
    llm_safety = agent_orchestrator.run_safety(
        draft_output, recommendations, patient_context
    )
    combined_text = "\n".join(
        [str(message.content), str(draft_response), str(clinical_note)]
        + [json.dumps(rec, default=str) if isinstance(rec, dict) else str(rec) for rec in recommendations]
    )
    phi_regex = phi_detector.detect(combined_text)
    validator_result = safety_validator.validate(
        clinical_note if isinstance(clinical_note, str) else json.dumps(clinical_note, default=str),
        patient_context,
    )
    safety_passed = (
        llm_safety.get("passed", False)
        and validator_result.get("passed", True)
        and not phi_regex.get("detected")
    )
    safety_report = {
        "llm": llm_safety,
        "regex": phi_regex,
        "validator": validator_result,
        "passed": safety_passed,
    }
    emit("safety", "completed", {"safety": safety_report})

    # Audit
    audit_summary = agent_orchestrator.run_audit(
        message_payload, classification, safety_report
    )
    audit_log_id = create_audit_log_entry(
        message_payload, classification, safety_report, audit_summary
    , request_id)
    emit("audit", "completed", {"audit_log_id": audit_log_id})

    processing_time_ms = (datetime.utcnow() - start_time).total_seconds() * 1000
    update_metrics(processing_time_ms, safety_passed)
    analytics_repository.complete_record(
        request_id=request_id, processing_ms=processing_time_ms
    )

    recommendations_formatted = []
    for item in recommendations:
        if isinstance(item, dict):
            recommendations_formatted.append(
                f"{item.get('description', '').strip()} "
                f"(priority: {item.get('priority', 'routine')}, "
                f"source: {item.get('source', 'n/a')})"
            )
        else:
            recommendations_formatted.append(str(item))

    return {
        "request_id": request_id,
        "status": "completed",
        "classification": classification,
        "summary": summary_text,
        "recommendations": recommendations_formatted,
        "draft_response": draft_response,
        "clinical_note": clinical_note,
        "safety_check": safety_report,
        "guidelines": guidelines,
        "audit_log_id": audit_log_id,
        "processing_time_ms": processing_time_ms,
        "lab_summary": lab_summary,
        "decision_evidence": {
            "citations": citations,
            "medication_checks": med_checks,
        },
    }


# ==================== API ENDPOINTS ====================


@app.get("/", response_class=HTMLResponse)
async def ui_root():
    """Serve the built-in single-page UI."""

    if UI_TEMPLATE_PATH.exists():
        return HTMLResponse(content=UI_TEMPLATE_PATH.read_text(encoding="utf-8"))
    return HTMLResponse(content=UI_TEMPLATE)


@app.get("/health")
async def health_check():
    return {
        "status": "healthy",
        "service": settings.APP_NAME,
        "version": settings.APP_VERSION,
        "timestamp": datetime.utcnow().isoformat(),
    }


@app.get("/api/v1/inbox")
async def list_inbox(status: Optional[str] = None):
    return {"items": inbox_repository.list_items(status)}


@app.post("/api/v1/inbox")
async def create_inbox_item(payload: InboxCreateRequest):
    message_id = payload.message_id or str(uuid.uuid4())
    data = payload.model_dump()
    data["message_id"] = message_id
    item = inbox_repository.upsert_message(data, status="pending")
    return {"item": item.to_dict()}


@app.post("/api/v1/inbox/{message_id}/claim")
async def claim_inbox_item(message_id: str, claim: ClaimRequest):
    item = inbox_repository.claim(message_id, claim.user)
    if not item:
        raise HTTPException(status_code=404, detail="Inbox item not found")
    return {"item": item.to_dict()}


class CompleteRequest(BaseModel):
    summary: Optional[str] = None


@app.post("/api/v1/inbox/{message_id}/complete")
async def complete_inbox_item(message_id: str, payload: CompleteRequest):
    current = inbox_repository.get(message_id)
    item = inbox_repository.mark_completed(
        message_id,
        payload.summary,
        getattr(current, "last_draft_response", None),
    )
    if not item:
        raise HTTPException(status_code=404, detail="Inbox item not found")
    return {"item": item.to_dict()}


@app.post("/api/v1/analytics/{request_id}/manual-time")
async def log_manual_time(request_id: str, payload: ManualTimeRequest):
    analytics_repository.log_manual_time(request_id, payload.manual_time_ms)
    return {"status": "logged"}


@app.post("/api/v1/analytics/{request_id}/feedback")
async def log_feedback(request_id: str, payload: FeedbackRequest):
    analytics_repository.log_feedback(request_id, payload.score, payload.note)
    return {"status": "logged"}


@app.get("/api/v1/analytics/summary")
async def analytics_summary():
    return analytics_repository.summary()


@app.get("/api/v1/analytics/history")
async def analytics_history(limit: int = 50):
    return {"records": analytics_repository.list_records(limit=limit)}


@app.get("/api/v1/audit")
async def list_audit_logs(limit: int = 50):
    return {"records": audit_repository.list_records(limit)}


@app.get("/api/v1/audit/{audit_id}")
async def get_audit_log(audit_id: str):
    record = audit_repository.get_record(audit_id)
    if not record:
        raise HTTPException(status_code=404, detail="Audit log not found")
    return {"record": record}


@app.post("/api/v1/inbox/sync")
async def sync_inbox(payload: SyncRequest):
    orders = await asyncio.to_thread(
        fhir_client.get_service_requests, payload.patient_id, payload.limit
    )
    imported = []
    for order in orders:
        message_payload = {
            "message_id": order.get("id"),
            "patient_id": payload.patient_id,
            "message_type": payload.message_type,
            "priority": order.get("priority", "routine"),
            "content": f"Order {order.get('code')} is {order.get('status')} (intent {order.get('intent')}).",
            "metadata": {"source": "fhir_service_request"},
        }
        inbox_repository.upsert_message(message_payload, status="pending")
        imported.append(message_payload)
    return {"imported": imported}


@app.post("/api/v1/inbox/{message_id}/send")
async def send_draft(message_id: str, payload: SendDraftRequest):
    item = inbox_repository.get(message_id)
    if not item:
        raise HTTPException(status_code=404, detail="Inbox item not found")
    draft = payload.message or item.last_draft_response
    if not draft:
        raise HTTPException(status_code=400, detail="No draft available to send")
    result = await asyncio.to_thread(
        fhir_client.create_communication, item.patient_id, draft
    )
    inbox_repository.mark_completed(message_id, item.last_result_summary, draft)
    return {"status": "sent", "fhir_response": result}


@app.post("/api/v1/process", response_model=ProcessingResponse)
async def process_message(message: ClinicalMessage):
    request_id = str(uuid.uuid4())
    update_inbox_status(message, "processing")
    analytics_repository.start_record(request_id, json.loads(message.model_dump_json()))
    try:
        result = await asyncio.to_thread(run_pipeline_sync, message, request_id, None)
        update_inbox_status(
            message,
            "completed",
            summary=result.get("summary"),
            draft=result.get("draft_response"),
        )
        await manager.broadcast(
            {"type": "processing_complete", "request_id": request_id, "data": result}
        )
        return result
    except Exception as exc:
        logger.exception("Processing failed for request %s: %s", request_id, exc)
        update_inbox_status(message, "error")
        raise HTTPException(status_code=500, detail=str(exc))


@app.post("/api/v1/process/stream")
async def process_message_stream(message: ClinicalMessage):
    request_id = str(uuid.uuid4())
    progress_queue: asyncio.Queue = asyncio.Queue()
    loop = asyncio.get_running_loop()
    update_inbox_status(message, "processing")
    analytics_repository.start_record(request_id, json.loads(message.model_dump_json()))

    def progress_callback(event: Dict[str, Any]) -> None:
        loop.call_soon_threadsafe(progress_queue.put_nowait, event)

    pipeline_task = asyncio.create_task(
        asyncio.to_thread(run_pipeline_sync, message, request_id, progress_callback)
    )

    async def event_generator():
        try:
            yield f"data: {json.dumps({'event': 'started', 'request_id': request_id})}\n\n"
            while True:
                if pipeline_task.done() and progress_queue.empty():
                    result = pipeline_task.result()
                    update_inbox_status(
                        message,
                        "completed",
                        summary=result.get("summary"),
                        draft=result.get("draft_response"),
                    )
                    yield f"data: {json.dumps({'event': 'completed', 'result': result})}\n\n"
                    break
                try:
                    event = await asyncio.wait_for(progress_queue.get(), timeout=0.5)
                    yield f"data: {json.dumps(event)}\n\n"
                except asyncio.TimeoutError:
                    continue
        except Exception as exc:
            update_inbox_status(message, "error")
            yield f"data: {json.dumps({'event': 'error', 'message': str(exc)})}\n\n"

    return StreamingResponse(event_generator(), media_type="text/event-stream")


@app.websocket("/ws")
async def websocket_endpoint(websocket: WebSocket):
    await manager.connect(websocket)
    try:
        while True:
            data = await websocket.receive_text()
            await websocket.send_json(
                {
                    "type": "ack",
                    "message": data,
                    "timestamp": datetime.utcnow().isoformat(),
                }
            )
    except WebSocketDisconnect:
        manager.disconnect(websocket)


@app.get("/api/v1/patients/{patient_id}/history")
async def get_patient_history(patient_id: str):
    try:
        history = await asyncio.to_thread(fhir_client.get_patient_history, patient_id)
        return {"patient_id": patient_id, "history": history}
    except Exception as exc:
        raise HTTPException(status_code=500, detail=str(exc))


@app.get("/api/v1/guidelines/search")
async def search_guidelines(query: str, top_k: int = 5):
    try:
        results = await asyncio.to_thread(vector_search.search, query, top_k)
        return {"query": query, "results": results}
    except Exception as exc:
        raise HTTPException(status_code=500, detail=str(exc))


@app.post("/api/v1/safety/check")
async def safety_check(content: str):
    try:
        phi_result = phi_detector.detect(content)
        safety_result = safety_validator.validate(content)
        return {
            "phi_detected": phi_result["detected"],
            "phi_entities": phi_result.get("entities", []),
            "safety_passed": safety_result["passed"],
            "issues": safety_result.get("issues", []),
            "warnings": safety_result.get("warnings", []),
        }
    except Exception as exc:
        raise HTTPException(status_code=500, detail=str(exc))


@app.get("/api/v1/metrics")
async def get_metrics():
    with metrics_lock:
        total = metrics["total_processed"]
        avg_time = (
            metrics["aggregate_processing_time_ms"] / total if total else 0.0
        )
        return {
            "total_processed": total,
            "avg_processing_time_ms": avg_time,
            "safety_pass_rate": (
                metrics["safety_checks_passed"] / total if total else 0.0
            ),
            "active_connections": len(manager.active_connections),
            "timestamp": datetime.utcnow().isoformat(),
        }
if __name__ == "__main__":
    import uvicorn

    uvicorn.run(app, host="0.0.0.0", port=8000, log_level="info")
