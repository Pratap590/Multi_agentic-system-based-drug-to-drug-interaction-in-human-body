"""Persistent audit log storage."""

from __future__ import annotations

import json
from dataclasses import dataclass, asdict
from datetime import datetime
from pathlib import Path
from threading import Lock
from typing import Any, Dict, List


@dataclass
class AuditRecord:
    audit_id: str
    timestamp: str
    request_id: str
    patient_id: str
    payload: Dict[str, Any]

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)


class AuditRepository:
    def __init__(self, storage_path: str = "data/audit_store.json"):
        self.storage_path = Path(storage_path)
        self.storage_path.parent.mkdir(parents=True, exist_ok=True)
        self._lock = Lock()
        self._records: Dict[str, AuditRecord] = {}
        self._load()

    def _load(self) -> None:
        if not self.storage_path.exists():
            return
        try:
            data = json.loads(self.storage_path.read_text(encoding="utf-8"))
            for record in data:
                audit = AuditRecord(**record)
                self._records[audit.audit_id] = audit
        except Exception:
            backup = self.storage_path.with_suffix(".audit.corrupt.json")
            self.storage_path.replace(backup)
            self._records = {}

    def _persist(self) -> None:
        payload = [record.to_dict() for record in self._records.values()]
        self.storage_path.write_text(json.dumps(payload, indent=2), encoding="utf-8")

    def save(self, audit_id: str, request_id: str, patient_id: str, payload: Dict[str, Any]) -> None:
        record = AuditRecord(
            audit_id=audit_id,
            timestamp=datetime.utcnow().isoformat(),
            request_id=request_id,
            patient_id=patient_id,
            payload=payload,
        )
        with self._lock:
            self._records[audit_id] = record
            self._persist()

    def list_records(self, limit: int = 50) -> List[Dict[str, Any]]:
        with self._lock:
            records = list(self._records.values())
        records.sort(key=lambda r: r.timestamp, reverse=True)
        return [r.to_dict() for r in records[:limit]]

    def get_record(self, audit_id: str) -> Dict[str, Any] | None:
        with self._lock:
            record = self._records.get(audit_id)
        return record.to_dict() if record else None


__all__ = ["AuditRepository"]
