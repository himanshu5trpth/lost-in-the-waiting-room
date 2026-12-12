# Worked Examples — Lost in the Waiting Room (`/ready`)

## Example 1: Primary synthetic workflow (`tomorrow_clinic.json`)

```bash
python skills/ready/scripts/ready.py scan --fixture fixtures/tomorrow_clinic.json --verbose
```

- Verifies tenant isolation and SHA-256 source record provenance.
- Builds typed KG nodes and role-labelled `QualifiedRelation` hyperedges.
- Returns explicit gate status (`draft` or `review`) with owner accountability.

## Example 2: JSON-LD dry-run export

```bash
python skills/ready/scripts/ready.py export --fixture fixtures/unknown_need.json --format jsonld --dry-run
```

- Emits local-context JSON-LD 1.1 (`@context` + `@graph`) validated against `ontology/shapes.ttl`.

## Example 3: FHIR-shaped appointment + patient preferred language

```bash
python skills/ready/scripts/ready.py scan --fixture fixtures/fhir_supporting_information.json --format json --dry-run
```

- Ingests `Patient.communication.preferred` language and explicit `Appointment.supportingInformation` needs.
- Keeps ops-board findings/graph free of patient name labels.
