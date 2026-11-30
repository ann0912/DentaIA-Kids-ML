"""DentaGrowth — longitudinal rule-based tooth tracking.

Tracks tooth presence/absence across visits for a single patient.
No ML training required; driven entirely by rules and sequential records.
"""
from __future__ import annotations

import json
from dataclasses import dataclass, field
from datetime import date, datetime
from typing import Dict, List, Optional


@dataclass
class GrowthEvent:
    """A single annotated event for one tooth at one visit."""
    visit_date: str             # ISO 8601 date
    fdi: str                    # FDI code (e.g. "51", "16")
    event_type: str             # "present" | "absent" | "erupting" | "extracted" | "restored"
    score: Optional[float]      # detection confidence from upstream model
    source_run_id: str          # traceability back to inference run
    notes: str = ""


@dataclass
class ToothTimeline:
    """Full history for a single FDI tooth."""
    fdi: str
    events: List[GrowthEvent] = field(default_factory=list)

    @property
    def last_event(self) -> Optional[GrowthEvent]:
        return self.events[-1] if self.events else None

    @property
    def last_status(self) -> Optional[str]:
        return self.last_event.event_type if self.last_event else None


@dataclass
class PatientTimeline:
    """All tooth timelines for one patient."""
    patient_id: str
    teeth: Dict[str, ToothTimeline] = field(default_factory=dict)
    created_at: str = field(default_factory=lambda: datetime.utcnow().isoformat())
    updated_at: str = field(default_factory=lambda: datetime.utcnow().isoformat())


def update_timeline(
    timeline: PatientTimeline,
    visit_date: str,
    detections: List[Dict],
    run_id: str,
    absent_fdi_codes: Optional[List[str]] = None,
) -> PatientTimeline:
    """Update a patient timeline with detections from a new visit.

    Args:
        timeline: existing PatientTimeline to update (mutated in place).
        visit_date: ISO date of the visit (e.g. "2026-11-29").
        detections: list of dicts with keys:
                      "fdi" (str), "event_type" (str), "score" (float, optional).
        run_id: traceability run identifier.
        absent_fdi_codes: FDI codes explicitly marked absent in this visit.

    Returns:
        The updated PatientTimeline.
    """
    for det in detections:
        fdi = det.get("fdi")
        if not fdi:
            continue
        event = GrowthEvent(
            visit_date=visit_date,
            fdi=fdi,
            event_type=det.get("event_type", "present"),
            score=det.get("score"),
            source_run_id=run_id,
        )
        if fdi not in timeline.teeth:
            timeline.teeth[fdi] = ToothTimeline(fdi=fdi)
        timeline.teeth[fdi].events.append(event)

    for fdi in (absent_fdi_codes or []):
        event = GrowthEvent(
            visit_date=visit_date,
            fdi=fdi,
            event_type="absent",
            score=None,
            source_run_id=run_id,
        )
        if fdi not in timeline.teeth:
            timeline.teeth[fdi] = ToothTimeline(fdi=fdi)
        timeline.teeth[fdi].events.append(event)

    timeline.updated_at = datetime.utcnow().isoformat()
    return timeline


def summarize_timeline(timeline: PatientTimeline) -> Dict:
    """Produce a structured summary of the patient's tooth timeline.

    Returns a dict suitable for JSON serialisation and backend integration.
    Does NOT infer clinical diagnoses.
    """
    summary_teeth = {}
    for fdi, tooth in timeline.teeth.items():
        summary_teeth[fdi] = {
            "fdi": fdi,
            "last_status": tooth.last_status,
            "visit_count": len(tooth.events),
            "events": [
                {
                    "visit_date": e.visit_date,
                    "event_type": e.event_type,
                    "score": e.score,
                    "source_run_id": e.source_run_id,
                    "notes": e.notes,
                }
                for e in tooth.events
            ],
        }

    present_now  = [f for f, t in timeline.teeth.items() if t.last_status == "present"]
    absent_now   = [f for f, t in timeline.teeth.items() if t.last_status == "absent"]
    erupting_now = [f for f, t in timeline.teeth.items() if t.last_status == "erupting"]

    return {
        "schema_version": "1.0",
        "patient_id": timeline.patient_id,
        "created_at": timeline.created_at,
        "updated_at": timeline.updated_at,
        "total_teeth_tracked": len(timeline.teeth),
        "present_now": sorted(present_now),
        "absent_now": sorted(absent_now),
        "erupting_now": sorted(erupting_now),
        "teeth": summary_teeth,
        "review_status": "pending_professional_review",
    }
