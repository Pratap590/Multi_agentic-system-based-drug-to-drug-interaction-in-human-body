"""
Lightweight inbox repository for triaging clinical messages.
"""

from __future__ import annotations

import json
from dataclasses import asdict, dataclass, field
from datetime import datetime
from pathlib import Path
from threading import Lock
from typing import Any, Dict, List, Optional


@dataclass
class InboxItem:
    message_id: str
    patient_id: str
    message_type: str
    priority: str
    content: str
    status: str = "pending"  # pending | claimed | processing | completed
    created_at: str = field(default_factory=lambda: datetime.utcnow().isoformat())
    updated_at: str = field(default_factory=lambda: datetime.utcnow().isoformat())
    assigned_to: Optional[str] = None
    metadata: Dict[str, Any] = field(default_factory=dict)
    last_result_summary: Optional[str] = None
    last_draft_response: Optional[str] = None

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)

    def touch(self, status: Optional[str] = None) -> None:
        if status:
            self.status = status
        self.updated_at = datetime.utcnow().isoformat()


class InboxRepository:
    """Thread-safe repository backed by a JSON file."""

    def __init__(self, storage_path: str = "data/inbox_store.json"):
        self.storage_path = Path(storage_path)
        self.storage_path.parent.mkdir(parents=True, exist_ok=True)
        self._lock = Lock()
        self._items: Dict[str, InboxItem] = {}
        self._load()

    def _load(self) -> None:
        if not self.storage_path.exists():
            return
        try:
            data = json.loads(self.storage_path.read_text(encoding="utf-8"))
            for item_data in data:
                item = InboxItem(**item_data)
                self._items[item.message_id] = item
        except Exception:
            # Corrupted store; start fresh but keep file for inspection
            backup = self.storage_path.with_suffix(".corrupt.json")
            self.storage_path.replace(backup)
            self._items = {}

    def _persist(self) -> None:
        payload = [item.to_dict() for item in self._items.values()]
        self.storage_path.write_text(json.dumps(payload, indent=2), encoding="utf-8")

    def list_items(self, status: Optional[str] = None) -> List[Dict[str, Any]]:
        with self._lock:
            items = list(self._items.values())
        if status:
            items = [item for item in items if item.status == status]
        items.sort(key=lambda i: i.created_at, reverse=True)
        return [item.to_dict() for item in items]

    def get(self, message_id: str) -> Optional[InboxItem]:
        with self._lock:
            item = self._items.get(message_id)
        return item

    def upsert_message(self, payload: Dict[str, Any], status: str = "pending") -> InboxItem:
        with self._lock:
            existing = self._items.get(payload["message_id"])
            if existing:
                existing.priority = payload.get("priority", existing.priority)
                existing.content = payload.get("content", existing.content)
                existing.message_type = payload.get("message_type", existing.message_type)
                existing.touch(status=status or existing.status)
                item = existing
            else:
                item = InboxItem(
                    message_id=payload["message_id"],
                    patient_id=payload["patient_id"],
                    message_type=payload.get("message_type", "patient_message"),
                    priority=payload.get("priority", "routine"),
                    content=payload.get("content", ""),
                    status=status,
                    metadata=payload.get("metadata", {}),
                )
                self._items[item.message_id] = item
            self._persist()
            return item

    def claim(self, message_id: str, user: str) -> Optional[InboxItem]:
        with self._lock:
            item = self._items.get(message_id)
            if not item:
                return None
            item.assigned_to = user
            item.touch(status="claimed")
            self._persist()
            return item

    def mark_processing(self, message_id: str) -> Optional[InboxItem]:
        with self._lock:
            item = self._items.get(message_id)
            if not item:
                return None
            item.touch(status="processing")
            self._persist()
            return item

    def mark_completed(
        self,
        message_id: str,
        summary: Optional[str] = None,
        draft: Optional[str] = None,
    ) -> Optional[InboxItem]:
        with self._lock:
            item = self._items.get(message_id)
            if not item:
                return None
            item.last_result_summary = summary
            item.last_draft_response = draft
            item.touch(status="completed")
            self._persist()
            return item

    def delete(self, message_id: str) -> bool:
        with self._lock:
            if message_id in self._items:
                del self._items[message_id]
                self._persist()
                return True
            return False


__all__ = ["InboxRepository", "InboxItem"]
