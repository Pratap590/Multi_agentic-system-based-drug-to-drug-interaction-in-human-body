"""
Lightweight analytics store for tracking productivity metrics and feedback.
"""

from __future__ import annotations

import json
from dataclasses import asdict, dataclass, field
from datetime import datetime
from pathlib import Path
from threading import Lock
from typing import Any, Dict, List, Optional


@dataclass
class InteractionRecord:
    request_id: str
    message_id: str
    patient_id: str
    message_type: str
    started_at: str
    completed_at: Optional[str] = None
    processing_ms: Optional[float] = None
    manual_time_ms: Optional[float] = None
    feedback_score: Optional[int] = None
    feedback_note: Optional[str] = None
    user: Optional[str] = None

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)


class AnalyticsRepository:
    def __init__(self, storage_path: str = "data/analytics_store.json"):
        self.storage_path = Path(storage_path)
        self.storage_path.parent.mkdir(parents=True, exist_ok=True)
        self._lock = Lock()
        self._records: Dict[str, InteractionRecord] = {}
        self._load()

    def _load(self) -> None:
        if not self.storage_path.exists():
            return
        try:
            data = json.loads(self.storage_path.read_text(encoding="utf-8"))
            for rec in data:
                record = InteractionRecord(**rec)
                self._records[record.request_id] = record
        except Exception:
            backup = self.storage_path.with_suffix(".analytics.corrupt.json")
            self.storage_path.replace(backup)
            self._records = {}

    def _persist(self) -> None:
        payload = [record.to_dict() for record in self._records.values()]
        self.storage_path.write_text(json.dumps(payload, indent=2), encoding="utf-8")

    def start_record(
        self,
        request_id: str,
        message: Dict[str, Any],
        started_at: Optional[str] = None,
    ) -> None:
        started_at = started_at or datetime.utcnow().isoformat()
        record = InteractionRecord(
            request_id=request_id,
            message_id=message.get("message_id"),
            patient_id=message.get("patient_id"),
            message_type=message.get("message_type", "patient_message"),
            started_at=started_at,
            user=message.get("metadata", {}).get("submitted_by"),
        )
        with self._lock:
            self._records[request_id] = record
            self._persist()

    def complete_record(
        self,
        request_id: str,
        processing_ms: float,
        completed_at: Optional[str] = None,
    ) -> None:
        with self._lock:
            record = self._records.get(request_id)
            if not record:
                return
            record.processing_ms = processing_ms
            record.completed_at = completed_at or datetime.utcnow().isoformat()
            self._persist()

    def log_manual_time(self, request_id: str, manual_ms: float) -> None:
        with self._lock:
            record = self._records.get(request_id)
            if not record:
                return
            record.manual_time_ms = manual_ms
            self._persist()

    def log_feedback(
        self, request_id: str, score: int, note: Optional[str] = None
    ) -> None:
        with self._lock:
            record = self._records.get(request_id)
            if not record:
                return
            record.feedback_score = score
            record.feedback_note = note
            self._persist()

    def list_records(self, limit: int = 100) -> List[Dict[str, Any]]:
        with self._lock:
            records = list(self._records.values())
        records.sort(key=lambda r: r.started_at, reverse=True)
        return [rec.to_dict() for rec in records[:limit]]

    def summary(self) -> Dict[str, Any]:
        with self._lock:
            records = list(self._records.values())
        if not records:
            return {
                "total_cases": 0,
                "avg_processing_ms": 0,
                "avg_manual_ms": 0,
                "avg_feedback": None,
                "avg_time_saved_percent": None,
            }
        total_cases = len(records)
        avg_processing = sum(
            rec.processing_ms or 0 for rec in records
        ) / max(1, total_cases)
        manual_times = [rec.manual_time_ms for rec in records if rec.manual_time_ms]
        avg_manual = sum(manual_times) / len(manual_times) if manual_times else None
        feedback_scores = [rec.feedback_score for rec in records if rec.feedback_score]
        avg_feedback = (
            sum(feedback_scores) / len(feedback_scores) if feedback_scores else None
        )
        savings = []
        for rec in records:
            if rec.manual_time_ms and rec.manual_time_ms > 0 and rec.processing_ms:
                saved = rec.manual_time_ms - rec.processing_ms
                savings.append((saved / rec.manual_time_ms) * 100)
        avg_savings = sum(savings) / len(savings) if savings else None
        return {
            "total_cases": total_cases,
            "avg_processing_ms": avg_processing,
            "avg_manual_ms": avg_manual,
            "avg_feedback": avg_feedback,
            "avg_time_saved_percent": avg_savings,
        }


__all__ = ["AnalyticsRepository"]
