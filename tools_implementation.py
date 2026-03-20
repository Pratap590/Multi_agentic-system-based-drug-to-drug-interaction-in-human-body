"""
Operational tools for the Clinical AI Assistant.
"""

from __future__ import annotations

import hashlib
import logging
import re
from datetime import datetime
from typing import Any, Dict, List, Optional

import numpy as np
import requests

try:  # pragma: no cover - optional dependency
    import faiss  # type: ignore
except ImportError:  # pragma: no cover - optional dependency
    faiss = None

logger = logging.getLogger(__name__)


# ==================== FHIR CLIENT ====================


class FHIRClient:
    """Minimal FHIR R4 client with graceful fallbacks."""

    def __init__(self, base_url: str, api_key: Optional[str] = None):
        self.base_url = base_url.rstrip("/")
        self.api_key = api_key
        self.headers = {
            "Content-Type": "application/fhir+json",
            "Accept": "application/fhir+json",
        }
        if api_key:
            self.headers["Authorization"] = f"Bearer {api_key}"

    def _request(
        self, method: str, endpoint: str, payload: Optional[Dict[str, Any]] = None
    ) -> Dict[str, Any]:
        """Perform a REST call to the configured FHIR server."""

        url = f"{self.base_url}/{endpoint}"
        try:
            response = requests.request(
                method=method,
                url=url,
                headers=self.headers,
                json=payload,
                timeout=15,
            )
            response.raise_for_status()
            return response.json()
        except requests.RequestException as exc:
            logger.warning("FHIR request failed: %s", exc)
            return {"error": str(exc)}

    def get_patient(self, patient_id: str) -> Dict[str, Any]:
        data = self._request("GET", f"Patient/{patient_id}")
        if "error" in data:
            return self._mock_patient(patient_id)

        return {
            "id": data.get("id"),
            "name": self._extract_name(data.get("name", [])),
            "birthDate": data.get("birthDate"),
            "gender": data.get("gender"),
            "telecom": data.get("telecom", []),
            "address": data.get("address", []),
        }

    def get_conditions(self, patient_id: str) -> List[Dict[str, Any]]:
        data = self._request(
            "GET", f"Condition?patient={patient_id}&clinical-status=active"
        )
        if "error" in data or "entry" not in data:
            return self._mock_conditions()

        conditions: List[Dict[str, Any]] = []
        for entry in data.get("entry", []):
            resource = entry.get("resource", {})
            conditions.append(
                {
                    "id": resource.get("id"),
                    "name": self._extract_code_text(resource.get("code")),
                    "onset": resource.get("onsetDateTime", "Unknown"),
                }
            )
        return conditions

    def get_medications(self, patient_id: str) -> List[Dict[str, Any]]:
        data = self._request(
            "GET", f"MedicationRequest?patient={patient_id}&status=active"
        )
        if "error" in data or "entry" not in data:
            return self._mock_medications()

        medications: List[Dict[str, Any]] = []
        for entry in data.get("entry", []):
            resource = entry.get("resource", {})
            medications.append(
                {
                    "id": resource.get("id"),
                    "name": self._extract_medication_name(resource),
                    "dosage": self._extract_dosage(resource.get("dosageInstruction", [])),
                    "status": resource.get("status"),
                }
            )
        return medications

    def get_encounters(self, patient_id: str, limit: int = 5) -> List[Dict[str, Any]]:
        data = self._request(
            "GET", f"Encounter?patient={patient_id}&_count={limit}&_sort=-date"
        )
        if "error" in data or "entry" not in data:
            return self._mock_encounters()

        encounters: List[Dict[str, Any]] = []
        for entry in data.get("entry", []):
            resource = entry.get("resource", {})
            encounters.append(
                {
                    "id": resource.get("id"),
                    "date": resource.get("period", {}).get("start"),
                    "type": resource.get("type", [{}])[0].get("text", "Unknown"),
                    "reason_code": self._extract_code_text(
                        resource.get("reasonCode", [{}])[0]
                    ),
                }
            )
        return encounters

    def get_observations(
        self,
        patient_id: str,
        category: Optional[str] = None,
        limit: int = 5,
    ) -> List[Dict[str, Any]]:
        endpoint = f"Observation?patient={patient_id}&_count={limit}&_sort=-date"
        if category:
            endpoint += f"&category={category}"
        data = self._request("GET", endpoint)
        if "error" in data or "entry" not in data:
            return []
        observations: List[Dict[str, Any]] = []
        for entry in data.get("entry", []):
            resource = entry.get("resource", {})
            observations.append(
                {
                    "id": resource.get("id"),
                    "code": self._extract_code_text(resource.get("code")),
                    "status": resource.get("status"),
                    "date": resource.get("effectiveDateTime"),
                    "value": self._extract_observation_value(resource),
                    "reference_range": resource.get("referenceRange", []),
                }
            )
        return observations

    def get_diagnostic_reports(self, patient_id: str, limit: int = 3) -> List[Dict[str, Any]]:
        data = self._request(
            "GET",
            f"DiagnosticReport?patient={patient_id}&_count={limit}&_sort=-issued",
        )
        if "error" in data or "entry" not in data:
            return []
        reports: List[Dict[str, Any]] = []
        for entry in data.get("entry", []):
            resource = entry.get("resource", {})
            reports.append(
                {
                    "id": resource.get("id"),
                    "status": resource.get("status"),
                    "category": self._extract_code_text(
                        (resource.get("category") or [{}])[0]
                    ),
                    "code": self._extract_code_text(resource.get("code")),
                    "issued": resource.get("issued"),
                    "conclusion": resource.get("conclusion"),
                }
            )
        return reports

    def get_patient_history(self, patient_id: str) -> Dict[str, Any]:
        """Aggregate patient history data."""

        return {
            "demographics": self.get_patient(patient_id),
            "conditions": self.get_conditions(patient_id),
            "medications": self.get_medications(patient_id),
            "encounters": self.get_encounters(patient_id, limit=10),
            "recent_labs": self.get_observations(patient_id, limit=10),
            "diagnostic_reports": self.get_diagnostic_reports(patient_id),
            "lab_orders": self.get_service_requests(patient_id),
        }

    @staticmethod
    def _extract_name(names: List[Dict[str, Any]]) -> str:
        if not names:
            return "Unknown"
        name = names[0]
        given = " ".join(name.get("given", []))
        family = name.get("family", "")
        return f"{given} {family}".strip() or "Unknown"

    def _extract_code_text(self, code: Optional[Dict[str, Any]]) -> str:
        if not code:
            return "Unknown"
        if "text" in code:
            return code["text"]
        if "coding" in code and code["coding"]:
            return code["coding"][0].get("display", "Unknown")
        return "Unknown"

    def _extract_medication_name(self, resource: Dict[str, Any]) -> str:
        med_ref = resource.get("medicationCodeableConcept")
        if med_ref:
            return self._extract_code_text(med_ref)
        return "Unknown medication"

    @staticmethod
    def _extract_dosage(dosage_instructions: List[Dict[str, Any]]) -> str:
        if not dosage_instructions:
            return "Unknown dosage"
        instruction = dosage_instructions[0]
        if instruction.get("text"):
            return instruction["text"]
        dose = instruction.get("doseAndRate", [{}])[0].get("doseQuantity", {})
        value = dose.get("value", "")
        unit = dose.get("unit", "")
        return f"{value} {unit}".strip() or "Unknown dosage"

    @staticmethod
    def _mock_patient(patient_id: str) -> Dict[str, Any]:
        return {
            "id": patient_id,
            "name": "Alex Patient",
            "birthDate": "1980-01-01",
            "gender": "unknown",
            "telecom": [],
            "address": [],
        }

    @staticmethod
    def _mock_conditions() -> List[Dict[str, Any]]:
        return [
            {"id": "cond-1", "name": "Hypertension", "onset": "2018-03-12"},
            {"id": "cond-2", "name": "Type 2 Diabetes", "onset": "2020-10-01"},
        ]

    @staticmethod
    def _mock_medications() -> List[Dict[str, Any]]:
        return [
            {"id": "med-1", "name": "Metformin 500mg", "dosage": "500mg BID"},
            {"id": "med-2", "name": "Lisinopril 10mg", "dosage": "10mg daily"},
        ]

    @staticmethod
    def _mock_encounters() -> List[Dict[str, Any]]:
        return [
            {
                "id": "enc-1",
                "date": "2024-01-10T09:00:00Z",
                "type": "Office Visit",
                "reason_code": "Routine follow-up",
            },
            {
                "id": "enc-2",
                "date": "2023-11-05T13:00:00Z",
                "type": "Telehealth",
                "reason_code": "Medication adjustment",
            },
        ]

    def get_service_requests(
        self, patient_id: str, limit: int = 5, code: Optional[str] = None
    ) -> List[Dict[str, Any]]:
        endpoint = f"ServiceRequest?patient={patient_id}&_count={limit}&_sort=-authored"
        if code:
            endpoint += f"&code={code}"
        data = self._request("GET", endpoint)
        if "error" in data or "entry" not in data:
            return []
        orders: List[Dict[str, Any]] = []
        for entry in data.get("entry", []):
            resource = entry.get("resource", {})
            orders.append(
                {
                    "id": resource.get("id"),
                    "status": resource.get("status"),
                    "intent": resource.get("intent"),
                    "code": self._extract_code_text(resource.get("code")),
                    "authored": resource.get("authoredOn"),
                    "priority": resource.get("priority"),
                }
            )
        return orders

    def create_communication(
        self,
        patient_id: str,
        message: str,
        category: str = "notification",
    ) -> Dict[str, Any]:
        payload = {
            "resourceType": "Communication",
            "status": "completed",
            "category": [
                {
                    "coding": [
                        {
                            "system": "http://terminology.hl7.org/CodeSystem/communication-category",
                            "code": category,
                        }
                    ]
                }
            ],
            "subject": {"reference": f"Patient/{patient_id}"},
            "sent": datetime.utcnow().isoformat() + "Z",
            "payload": [{"contentString": message}],
        }
        return self._request("POST", "Communication", payload)

    def _extract_observation_value(self, resource: Dict[str, Any]) -> str:
        if "valueQuantity" in resource:
            qty = resource["valueQuantity"]
            return f"{qty.get('value', '')} {qty.get('unit', '')}".strip()
        if "valueString" in resource:
            return resource["valueString"]
        if "valueCodeableConcept" in resource:
            return self._extract_code_text(resource["valueCodeableConcept"])
        return "Unknown"


# ==================== VECTOR SEARCH ====================


class VectorSearch:
    """FAISS-based in-memory vector search for clinical guidelines."""

    def __init__(self, index_name: str, use_faiss: bool = True, dimension: int = 384):
        self.index_name = index_name
        self.dimension = dimension
        self.use_faiss = use_faiss and faiss is not None
        self.documents: List[Dict[str, Any]] = []
        self.embeddings: List[np.ndarray] = []

        if self.use_faiss:
            self.index = faiss.IndexFlatIP(self.dimension)
        else:
            self.index = None

        self._ensure_seed_documents()

    def _ensure_seed_documents(self) -> None:
        if self.documents:
            return

        seed_documents = [
            {
                "id": "guide-acute-pain",
                "title": "Management of Acute Pain in Adults",
                "content": (
                    "Assess pain scale, rule out red flags, start with acetaminophen "
                    "or NSAIDs unless contraindicated. Escalate care if neurological "
                    "deficits or hemodynamic instability present."
                ),
                "source": "American Pain Society 2023",
                "category": "pain_management",
            },
            {
                "id": "guide-fever",
                "title": "Adult Fever Management",
                "content": (
                    "Fever >101F warrants antipyretic therapy. Encourage fluids, "
                    "monitor vitals, and evaluate for infectious sources."
                ),
                "source": "CDC 2023",
                "category": "fever_management",
            },
            {
                "id": "guide-hypertension",
                "title": "Hypertension Follow-up",
                "content": (
                    "Target BP <130/80 in most adults with comorbidities. Reinforce "
                    "lifestyle modifications and medication adherence."
                ),
                "source": "ACC/AHA 2023",
                "category": "cardiology",
            },
            {
                "id": "guide-diabetes-a1c",
                "title": "ADA 2024 Standards of Medical Care - Glycemic Goals",
                "content": (
                    "For many nonpregnant adults, an A1c target of <7% is appropriate."
                    " Consider less stringent goals (<8%) for patients with history of hypoglycemia,"
                    " advanced complications, or limited life expectancy."
                ),
                "source": "American Diabetes Association 2024",
                "category": "endocrinology",
                "citation": "ADA Standards of Care 2024, Section 6",
            },
            {
                "id": "guide-potassium",
                "title": "Management of Hypokalemia",
                "content": (
                    "Evaluate for medication causes (diuretics, insulin shifts)."
                    " Mild hypokalemia (3.0-3.4 mmol/L) can often be managed with oral replacement and diet."
                ),
                "source": "UpToDate 2024",
                "category": "electrolytes",
                "citation": "UpToDate: Clinical manifestations and treatment of hypokalemia",
            },
        ]
        self.index_documents(seed_documents)

    def index_documents(self, documents: List[Dict[str, Any]]) -> None:
        for doc in documents:
            embedding = self._get_embedding(doc["content"])
            vector = np.array([embedding], dtype=np.float32)
            self.documents.append(doc)
            self.embeddings.append(vector[0])
            if self.use_faiss and self.index is not None:
                self.index.add(vector)

    def _get_embedding(self, text: str) -> np.ndarray:
        digest = hashlib.sha256(text.encode("utf-8")).digest()
        # Repeat digest to fill dimension, then normalize.
        repeated = (digest * (self.dimension // len(digest) + 1))[: self.dimension]
        vector = np.frombuffer(repeated, dtype=np.uint8).astype(np.float32)
        norm = np.linalg.norm(vector)
        if norm == 0:
            return vector
        return vector / norm

    def search(
        self, query: str, top_k: int = 5, filter_dict: Optional[Dict[str, Any]] = None
    ) -> List[Dict[str, Any]]:
        if not query:
            return []

        query_vec = self._get_embedding(query)
        if self.use_faiss and self.index is not None and self.index.ntotal > 0:
            distances, indices = self.index.search(
                np.array([query_vec], dtype=np.float32), top_k
            )
            results: List[Dict[str, Any]] = []
            for score, idx in zip(distances[0], indices[0]):
                if idx == -1 or idx >= len(self.documents):
                    continue
                doc = self.documents[idx]
                if self._filter_matches(doc, filter_dict):
                    results.append({**doc, "score": float(score)})
            return results

        # Fallback cosine similarity
        sims = []
        for doc, emb in zip(self.documents, self.embeddings):
            if not self._filter_matches(doc, filter_dict):
                continue
            score = float(np.dot(query_vec, emb))
            sims.append((score, doc))

        sims.sort(key=lambda item: item[0], reverse=True)
        return [{**doc, "score": score} for score, doc in sims[:top_k]]

    @staticmethod
    def _filter_matches(doc: Dict[str, Any], filters: Optional[Dict[str, Any]]) -> bool:
        if not filters:
            return True
        return all(doc.get(key) == value for key, value in filters.items())


# ==================== PHI DETECTOR ====================


class PHIDetector:
    """Detect PHI entities using regex heuristics."""

    PATTERNS = {
        "name": r"(?<![A-Za-z'])\b[A-Z][a-z]+ [A-Z][a-z]+\b",
        "phone": r"\b\d{3}[-.]?\d{3}[-.]?\d{4}\b",
        "email": r"\b[A-Za-z0-9._%+-]+@[A-Za-z0-9.-]+\.[A-Z|a-z]{2,}\b",
        "ssn": r"\b\d{3}-\d{2}-\d{4}\b",
        "mrn": r"\b(MRN|Patient ID)[:\s]*[A-Z0-9-]+\b",
        "date": r"\b\d{1,2}[/-]\d{1,2}[/-]\d{2,4}\b",
        "zip": r"\b\d{5}(?:-\d{4})?\b",
    }

    def detect(self, text: str) -> Dict[str, Any]:
        entities = []
        for label, pattern in self.PATTERNS.items():
            for match in re.finditer(pattern, text or "", re.IGNORECASE):
                value = match.group()
                if label == "name" and ("'" in value or value.lower().startswith(("ive", "weve"))):
                    continue
                entities.append(
                    {
                        "type": label,
                        "value": value,
                        "start": match.start(),
                        "end": match.end(),
                    }
                )

        return {
            "detected": bool(entities),
            "entity_count": len(entities),
            "entities": entities,
            "confidence": "high" if entities else "low",
        }


# ==================== SAFETY VALIDATOR ====================


class SafetyValidator:
    """Validate clinical content for contraindications and red flags."""

    CONTRAINDICATED_COMBINATIONS = {
        ("warfarin", "aspirin"): "Increased bleeding risk",
        ("ace inhibitor", "pregnancy"): "Teratogenic risk",
        ("metformin", "renal failure"): "Risk of lactic acidosis",
        ("nsaid", "peptic ulcer"): "GI bleeding risk",
    }

    SAFETY_FLAGS = [
        "emergency",
        "chest pain",
        "difficulty breathing",
        "loss of consciousness",
        "severe bleeding",
    ]

    def validate(
        self, content: str, patient_context: Optional[Dict[str, Any]] = None
    ) -> Dict[str, Any]:
        issues: List[Dict[str, Any]] = []
        warnings: List[Dict[str, Any]] = []

        lower_content = (content or "").lower()
        for flag in self.SAFETY_FLAGS:
            if flag in lower_content:
                issues.append(
                    {
                        "type": "safety_flag",
                        "message": f"Detected critical term '{flag}'",
                        "severity": "high",
                    }
                )

        current_meds = {
            (med.get("name") or "").lower()
            for med in (patient_context or {}).get("current_medications", [])
        }
        for (drug_a, drug_b), rationale in self.CONTRAINDICATED_COMBINATIONS.items():
            if drug_a in lower_content and any(drug_b in med for med in current_meds):
                issues.append(
                    {
                        "type": "contraindication",
                        "message": rationale,
                        "severity": "high",
                    }
                )

        dosage_pattern = r"(\d+(?:\.\d+)?)\s*(mg|mcg|g|ml)"
        for match in re.finditer(dosage_pattern, lower_content, re.IGNORECASE):
            value = float(match.group(1))
            unit = match.group(2)
            if unit == "mg" and value > 5000:
                warnings.append(
                    {
                        "type": "dosage_warning",
                        "message": f"High dosage detected: {value}{unit}",
                        "severity": "medium",
                    }
                )

        return {
            "passed": not issues,
            "issues": issues,
            "warnings": warnings,
            "validation_timestamp": datetime.utcnow().isoformat(),
        }
