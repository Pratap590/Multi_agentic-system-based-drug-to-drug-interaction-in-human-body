"""
Phi-powered agents for the Clinical AI Assistant pipeline.
"""

from __future__ import annotations

import contextlib
import json
import re
from dataclasses import dataclass, field
from io import StringIO
from typing import Any, Dict, List

from phi.agent import Agent as PhiAgent
from phi.model.google import Gemini

from config_deployment import settings


def _build_model() -> Gemini:
    if not settings.GOOGLE_API_KEY:
        raise RuntimeError(
            "GOOGLE_API_KEY is not configured. Set it in .env to use Gemini agents."
        )
    return Gemini(
        id=settings.GEMINI_MODEL,
        api_key=settings.GOOGLE_API_KEY,
        temperature=0.2,
        max_output_tokens=1024,
    )


def _create_agent(name: str, instructions: List[str]) -> PhiAgent:
    return PhiAgent(
        name=name,
        model=_build_model(),
        instructions=instructions,
        show_tool_calls=False,
        markdown=True,
    )


def _balanced_brace_block(text: str) -> str | None:
    start = text.find("{")
    if start == -1:
        return None

    depth = 0
    for idx in range(start, len(text)):
        char = text[idx]
        if char == "{":
            depth += 1
        elif char == "}":
            depth -= 1
            if depth == 0:
                return text[start : idx + 1]
    return None


def _extract_json_payload(text: str) -> Any:
    stripped = text.strip()

    candidates = []

    # Remove fenced code blocks, if present
    if stripped.startswith("```") and stripped.endswith("```"):
        inner = re.sub(r"^```(?:json)?", "", stripped, flags=re.IGNORECASE).strip()
        inner = re.sub(r"```$", "", inner).strip()
        candidates.append(inner)

    candidates.append(stripped)

    # Add any balanced brace sequence
    block = _balanced_brace_block(stripped)
    if block:
        candidates.append(block)

    # Try every candidate
    for candidate in candidates:
        try:
            return json.loads(candidate, strict=False)
        except json.JSONDecodeError:
            continue

    raise ValueError(f"Agent response did not contain valid JSON payload: {text}")


@dataclass
class AgentOrchestrator:
    intake_agent: PhiAgent = field(
        default_factory=lambda: _create_agent(
            "Clinical Intake Agent",
            instructions=[
                "Classify patient portal messages.",
                "Return structured JSON with fields: urgency_level, category, chief_complaint, "
                "key_symptoms (list), medications_mentioned (list), triage_note.",
            ],
        )
    )
    summarizer_agent: PhiAgent = field(
        default_factory=lambda: _create_agent(
            "Summarizer Agent",
            instructions=[
                "Synthesize patient context into concise summaries.",
                "Always respond with JSON containing: summary_text, pertinent_history (list), timeline (list).",
            ],
        )
    )
    decision_agent: PhiAgent = field(
        default_factory=lambda: _create_agent(
            "Decision Agent",
            instructions=[
                "Use provided guidelines to craft evidence-based recommendations.",
                "Return JSON with recommendations (list of objects containing description, rationale, priority, source).",
            ],
        )
    )
    draft_agent: PhiAgent = field(
        default_factory=lambda: _create_agent(
            "Draft Agent",
            instructions=[
                "Create empathetic patient responses and clinician notes.",
                "Respond with JSON having patient_response and clinical_note fields.",
            ],
        )
    )
    safety_agent: PhiAgent = field(
        default_factory=lambda: _create_agent(
            "Safety Agent",
            instructions=[
                "Review outputs for PHI exposure, accuracy, and hallucination risk.",
                "Return JSON with fields: phi_risk (low/medium/high), issues (list), recommendations (list), passed (bool).",
            ],
        )
    )
    lab_agent: PhiAgent = field(
        default_factory=lambda: _create_agent(
            "Lab Summarizer Agent",
            instructions=[
                "Interpret laboratory Observation and DiagnosticReport data.",
                "Return JSON with keys: status_overview (string), abnormal_findings (list of objects with name, value, reference_range, significance), patient_message.",
            ],
        )
    )
    audit_agent: PhiAgent = field(
        default_factory=lambda: _create_agent(
            "Audit Agent",
            instructions=[
                "Summarize processing for compliance logging.",
                "Return JSON with audit_summary and notable_actions (list).",
            ],
        )
    )

    def _invoke(self, agent: PhiAgent, prompt: str, expect_json: bool = True) -> Any:
        response_text = self._render_response(agent, prompt)
        if not expect_json:
            return response_text.strip()
        return _extract_json_payload(response_text)

    @staticmethod
    def _render_response(agent: PhiAgent, prompt: str) -> str:
        handler = getattr(agent, "run", None)
        if callable(handler):
            result = handler(prompt)
            if isinstance(result, str):
                return result
            if hasattr(result, "content"):
                return getattr(result, "content")
            return str(result)

        buffer = StringIO()
        with contextlib.redirect_stdout(buffer):
            agent.print_response(prompt, stream=False)
        return buffer.getvalue()

    def run_intake(self, message: Dict[str, Any]) -> Dict[str, Any]:
        prompt = f"""
You are triaging a patient message.
Metadata:
- Patient ID: {message.get('patient_id')}
- Message Type: {message.get('message_type')}
- Priority: {message.get('priority')}
- Timestamp: {message.get('timestamp')}

Message Content:
<<<{message.get('content')}>>>

Return ONLY JSON.
"""
        return self._invoke(self.intake_agent, prompt, expect_json=True)

    def run_summarizer(
        self,
        patient_context: Dict[str, Any],
        intake_summary: Dict[str, Any],
        original_message: Dict[str, Any],
    ) -> Dict[str, Any]:
        prompt = f"""
Patient context:
{json.dumps(patient_context, default=str)}

Intake summary:
{json.dumps(intake_summary, default=str)}

Message content:
{original_message.get('content')}

Return JSON with summary_text, pertinent_history (list) and timeline (list).
"""
        return self._invoke(self.summarizer_agent, prompt, expect_json=True)

    def run_decision(
        self,
        patient_context: Dict[str, Any],
        summarizer_output: Dict[str, Any],
        guidelines: List[Dict[str, Any]],
    ) -> Dict[str, Any]:
        prompt = f"""
Patient context:
{json.dumps(patient_context, default=str)}

Summary:
{json.dumps(summarizer_output, default=str)}

Retrieved guidelines:
{json.dumps(guidelines, default=str)}

Return JSON with:
- recommendations (list of objects containing description, rationale, priority, source)
- citations (list where each item references guideline id/source and exact snippet used)
- medication_checks (list of potential conflicts or NULL)
"""
        return self._invoke(self.decision_agent, prompt, expect_json=True)

    def run_draft(
        self,
        patient_context: Dict[str, Any],
        summarizer_output: Dict[str, Any],
        recommendations: List[Dict[str, Any]],
    ) -> Dict[str, Any]:
        prompt = f"""
Patient name: {patient_context.get('demographics', {}).get('name')}
Summary: {summarizer_output.get('summary_text')}
Recommendations: {json.dumps(recommendations, default=str)}

Write JSON with patient_response (empathetic portal reply) and clinical_note (structured clinical documentation).
"""
        return self._invoke(self.draft_agent, prompt, expect_json=True)

    def run_safety(
        self,
        draft_output: Dict[str, Any],
        recommendations: List[Dict[str, Any]],
        patient_context: Dict[str, Any],
    ) -> Dict[str, Any]:
        prompt = f"""
Patient context:
{json.dumps(patient_context, default=str)}

Recommendations:
{json.dumps(recommendations, default=str)}

Draft response and clinical note:
{json.dumps(draft_output, default=str)}

Return JSON with phi_risk (low/medium/high), issues (list), recommendations (list), passed (bool).
"""
        return self._invoke(self.safety_agent, prompt, expect_json=True)

    def run_lab_summary(
        self,
        patient_context: Dict[str, Any],
        observations: List[Dict[str, Any]],
        diagnostic_reports: List[Dict[str, Any]],
        lab_orders: List[Dict[str, Any]],
    ) -> Dict[str, Any]:
        prompt = f"""
Patient demographics:
{json.dumps(patient_context.get('demographics', {}), default=str)}

Recent lab observations:
{json.dumps(observations, default=str)}

Diagnostic reports:
{json.dumps(diagnostic_reports, default=str)}

Outstanding lab/service orders (with status):
{json.dumps(lab_orders, default=str)}

Return JSON with keys:
 - status_overview (string)
 - abnormal_findings (list of objects: name, value, reference_range, significance)
 - order_statuses (list where each item includes code, status, priority, action_needed)
 - patient_message (string explaining results plainly)
"""
        return self._invoke(self.lab_agent, prompt, expect_json=True)

    def run_audit(
        self,
        message: Dict[str, Any],
        classification: Dict[str, Any],
        safety_report: Dict[str, Any],
    ) -> Dict[str, Any]:
        prompt = f"""
Prepare a compliance-ready audit summary for the following message:
Message metadata: {json.dumps(message, default=str)}
Classification: {json.dumps(classification, default=str)}
Safety report: {json.dumps(safety_report, default=str)}

Return JSON with audit_summary and notable_actions (list).
"""
        return self._invoke(self.audit_agent, prompt, expect_json=True)


__all__ = ["AgentOrchestrator"]
