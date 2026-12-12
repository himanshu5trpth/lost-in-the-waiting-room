"""Domain engine for Lost in the Waiting Room (ready)."""
from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Dict, List

from evidence_store import EvidenceStore, SourceRecord, TenantIsolationError
from neurosymbolic import (
    GateDecision,
    GateInput,
    KGNode,
    KnowledgeHyperGraph,
    QualifiedRelation,
    WorkflowDAG,
    check_required_event,
    draft_gate,
    sanitize_untrusted_text,
)
from ontology_io import export_jsonld, validate_graph_shapes

SKILL_NAME = 'Lost in the Waiting Room'
SKILL_SLUG = 'lost-in-the-waiting-room'
ALIAS = 'ready'
VERSION = "0.1.0"
QUIP = 'Making sure the ASL interpreter is actually confirmed before the patient checks in at 8:00 AM.'


def _ref_id(value: Any) -> str:
    if isinstance(value, dict):
        ref = value.get("reference") or value.get("id") or ""
        return str(ref).rsplit("/", 1)[-1]
    if value is None:
        return ""
    return str(value).rsplit("/", 1)[-1]


def _patient_preferred_languages(patient: Dict[str, Any]) -> List[str]:
    langs: List[str] = []
    for comm in patient.get("communication", []) or []:
        if not isinstance(comm, dict):
            continue
        preferred = comm.get("preferred") is True
        if not preferred:
            # support extension-based preferred flag (FHIR extension pattern)
            for ext in comm.get("extension", []) or []:
                if not isinstance(ext, dict):
                    continue
                url = str(ext.get("url") or "").lower()
                if ext.get("valueBoolean") is True and "preferred" in url:
                    preferred = True
                for nested in ext.get("extension", []) or []:
                    if not isinstance(nested, dict):
                        continue
                    nurl = str(nested.get("url") or "").lower()
                    if nested.get("valueBoolean") is True and ("preferred" == nurl.rsplit("/", 1)[-1] or nurl.endswith("preferred")):
                        preferred = True
        if not preferred:
            continue
        lang = comm.get("language") or {}
        text = ""
        if isinstance(lang, dict):
            text = str(lang.get("text") or "").strip()
            if not text:
                for coding in lang.get("coding", []) or []:
                    if isinstance(coding, dict) and coding.get("display"):
                        text = str(coding["display"]).strip()
                        break
                    if isinstance(coding, dict) and coding.get("code"):
                        text = str(coding["code"]).strip()
                        break
        elif isinstance(lang, str):
            text = lang.strip()
        if text:
            langs.append(text)
    # preserve order, dedupe
    seen = set()
    out = []
    for l in langs:
        k = l.lower()
        if k not in seen:
            seen.add(k)
            out.append(l)
    return out


def _appointment_supporting_needs(appt: Dict[str, Any]) -> List[str]:
    needs: List[str] = []
    for item in appt.get("supportingInformation", []) or []:
        if not isinstance(item, dict):
            continue
        # explicit display/label only; do not infer from unrelated fields
        display = str(item.get("display") or "").strip()
        if display:
            needs.append(display)
            continue
        # explicit extension valueString/valueCodeableConcept.text as need label
        for ext in item.get("extension", []) or []:
            if not isinstance(ext, dict):
                continue
            val = ext.get("valueString") or ext.get("valueCode")
            if isinstance(val, str) and val.strip():
                needs.append(val.strip())
                break
            vcc = ext.get("valueCodeableConcept")
            if isinstance(vcc, dict):
                txt = str(vcc.get("text") or "").strip()
                if not txt:
                    for coding in vcc.get("coding", []) or []:
                        if isinstance(coding, dict) and (coding.get("display") or coding.get("code")):
                            txt = str(coding.get("display") or coding.get("code")).strip()
                            break
                if txt:
                    needs.append(txt)
                    break
    seen = set()
    out = []
    for n in needs:
        k = n.lower()
        if k not in seen:
            seen.add(k)
            out.append(n)
    return out


def _appointment_slot(appt: Dict[str, Any]) -> str:
    if appt.get("slot") is not None:
        if isinstance(appt["slot"], list):
            # FHIR slot references; keep as opaque refs, no patient labels
            refs = [_ref_id(s) for s in appt["slot"]]
            refs = [r for r in refs if r]
            return ",".join(refs) if refs else "unspecified-slot"
        return str(appt["slot"])
    start = appt.get("start")
    end = appt.get("end")
    if start and end:
        return f"{start}/{end}"
    if start:
        return str(start)
    return "unspecified-slot"


def _appointment_id(appt: Dict[str, Any]) -> str:
    if appt.get("id"):
        return str(appt["id"])
    ident = appt.get("identifier")
    if isinstance(ident, list) and ident:
        first = ident[0]
        if isinstance(first, dict):
            val = first.get("value") or first.get("id")
            if val:
                return str(val)
    return "appointment-unknown"


def _appointment_confirmed(appt: Dict[str, Any]) -> bool:
    if "confirmed" in appt:
        return bool(appt.get("confirmed"))
    status = str(appt.get("status") or "").lower()
    return status in {"booked", "fulfilled", "arrived"}


def _appointment_resource_id(appt: Dict[str, Any]) -> Optional[str]:
    if appt.get("resource_id") is not None:
        return appt.get("resource_id") or None
    # explicit participant actor reference for non-patient actors.
    # Prefer explicitly typed interpreter/translator/resource participants.
    best = None
    for p in appt.get("participant", []) or []:
        if not isinstance(p, dict):
            continue
        actor = p.get("actor") if isinstance(p.get("actor"), dict) else {}
        actor_ref = str(actor.get("reference") or "")
        if not actor_ref or actor_ref.lower().startswith("patient/"):
            continue
        status = str(p.get("status") or "").lower()
        if status not in {"accepted", "tentative"}:
            # only consider participants with an explicit participation status
            # that indicates reservation/acceptance; ignore declined/needs-action.
            pass
        actor_type = ""
        if isinstance(p.get("type"), list) and p.get("type"):
            first = p["type"][0]
            if isinstance(first, dict):
                actor_type = str(first.get("text") or "").strip().lower()
                if not actor_type:
                    codings = first.get("coding") if isinstance(first.get("coding"), list) else []
                    for c in codings:
                        if isinstance(c, dict) and (c.get("code") or c.get("display")):
                            actor_type = str(c.get("code") or c.get("display")).lower()
                            break
        is_interpreter = actor_type in {"interpreter", "translator", "resource"} or actor_ref.lower().startswith("relatedperson/")
        if status == "accepted" and is_interpreter:
            return _ref_id(actor)
    return best


def _index_patients(data: Dict[str, Any]) -> Dict[str, Dict[str, Any]]:
    out: Dict[str, Dict[str, Any]] = {}
    for p in data.get("patients", []) or []:
        if not isinstance(p, dict):
            continue
        pid = str(p.get("id") or "")
        if pid:
            out[pid] = p
            out[f"Patient/{pid}"] = p
    # allow single embedded patient object
    patient = data.get("patient")
    if isinstance(patient, dict):
        pid = str(patient.get("id") or "")
        if pid:
            out[pid] = patient
            out[f"Patient/{pid}"] = patient
    return out


def _appointment_patient_ref(appt: Dict[str, Any]) -> str:
    subject = appt.get("subject")
    if isinstance(subject, dict):
        return _ref_id(subject)
    for p in appt.get("participant", []) or []:
        if not isinstance(p, dict):
            continue
        actor = p.get("actor") if isinstance(p.get("actor"), dict) else {}
        ref = str(actor.get("reference") or "")
        if ref.lower().startswith("patient/"):
            return _ref_id(actor)
    return ""


def _resolve_explicit_need(appt: Dict[str, Any], patients: Dict[str, Dict[str, Any]]) -> Optional[str]:
    # existing simple format
    if "explicit_need" in appt:
        return appt.get("explicit_need")
    needs = _appointment_supporting_needs(appt)
    patient_ref = _appointment_patient_ref(appt)
    patient = patients.get(patient_ref) or patients.get(f"Patient/{patient_ref}")
    if patient:
        needs.extend(_patient_preferred_languages(patient))
    # dedupe while preserving order
    seen = set()
    merged = []
    for n in needs:
        k = n.lower()
        if k not in seen:
            seen.add(k)
            merged.append(n)
    if merged:
        return " + ".join(merged)
    # FHIR-shaped appointment with no explicit need signals -> unknown
    if appt.get("resourceType") == "Appointment" or "supportingInformation" in appt or "communication" in appt:
        return None
    return None


def run_workflow(
    data: Dict[str, Any],
    subcommand: str = 'scan',
    dry_run: bool = False,
    config: Dict[str, Any] | None = None,
) -> Dict[str, Any]:
    tenant_id = str(data.get("tenant_id") or (config or {}).get("tenant_id") or "")
    subject_id = str(data.get("subject_id") or "")
    policy_version = data.get("policy_version")
    feed_current = bool(data.get("feed_current", False))
    scope_complete = bool(data.get("scope_complete", False))

    if not tenant_id:
        raise TenantIsolationError("Missing tenant_id; cross-tenant guard blocked execution.")

    store = EvidenceStore(tenant_id=tenant_id)
    graph = KnowledgeHyperGraph(tenant_id=tenant_id)
    dag = WorkflowDAG()

    patients = _index_patients(data)
    appts = data.get("appointments", [])
    findings = []
    resource_slots = {}
    unresolved = False
    for a in appts:
        if not isinstance(a, dict):
            continue
        aid = _appointment_id(a)
        need = _resolve_explicit_need(a, patients)
        res = _appointment_resource_id(a)
        slot = _appointment_slot(a)
        confirmed = _appointment_confirmed(a)
        # ops-board safe node: no patient name/label, only appointment/need metadata
        graph.add_node(KGNode(aid, "AppointmentReadiness", f"{aid} ({slot})", {"need": need or "unknown"}))
        if need is None:
            unresolved = True
            findings.append({"kind": "unknown_preference", "status": "unknown", "item": aid, "detail": "Accommodation preference not recorded; request clarification (never infer from name or demographics).", "owner": "front-desk"})
        elif not confirmed or not res:
            unresolved = True
            findings.append({"kind": "missing_confirmation", "status": "not_observed", "item": aid, "detail": f"Requested '{need}' lacks confirmed resource reservation; visit remains booked.", "owner": "accessibility-coord"})
        else:
            key = (res, slot)
            if key in resource_slots:
                unresolved = True
                findings.append({"kind": "resource_overlap", "status": "conflicting", "item": aid, "detail": f"Resource {res} double-booked at {slot} with {resource_slots[key]}.", "owner": "accessibility-coord"})
            else:
                resource_slots[key] = aid
                findings.append({"kind": "ready", "status": "observed", "item": aid, "detail": f"'{need}' confirmed with {res} at {slot}.", "owner": "none"})
        graph.add_hyperedge(QualifiedRelation(f"acc-{aid}", "ReadinessRequirement", {"appointment": aid, "need": need or "unknown", "resource": res or "unassigned"}, (aid,), "accessibility", str(policy_version or "v1"), "observed" if (need is not None and confirmed and bool(res)) else "unknown"))

    decision = draft_gate(GateInput(
        tenant_matches=True,
        subject_verified=bool(subject_id),
        authorized=True,
        source_current=feed_current,
        evidence_complete=scope_complete and not unresolved,
        conflict_present=unresolved,
        policy_version_known=bool(policy_version),
    ))

    repo_root = Path(__file__).resolve().parents[3]
    ctx_path = repo_root / "ontology" / "context.jsonld"
    if not ctx_path.exists():
        ctx_path = Path(__file__).resolve().parents[1] / "assets" / "context.jsonld"
    jsonld = export_jsonld(graph, ctx_path)
    shape_errors = validate_graph_shapes(jsonld)
    if shape_errors:
        decision = GateDecision.REVIEW

    return {
        "skill": SKILL_NAME,
        "slug": SKILL_SLUG,
        "alias": ALIAS,
        "version": VERSION,
        "subcommand": subcommand,
        "dry_run": dry_run,
        "tenant_id": tenant_id,
        "subject_id": subject_id,
        "decision": decision.value,
        "feed_current": feed_current,
        "scope_complete": scope_complete,
        "findings": findings,
        "shape_errors": shape_errors,
        "record_count": len(store.all_records()),
        "node_count": len(graph.nodes),
        "hyperedge_count": len(graph.hyperedges),
        "jsonld": jsonld,
    }
