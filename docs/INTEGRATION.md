# Integration Matrix — Lost in the Waiting Room

- **Public demo:** Synthetic JSON fixtures only.
- **Clinical pilot target:** Institution-approved read-only FHIR R4 (`CapabilityStatement` verified) + SMART App Launch STU 2.2.
- **Supported read-only FHIR signals (synthetic/local):** `Appointment.supportingInformation` (explicit display/reference context) and `Patient.communication` preferred language (including preferred-language extension flags) for readiness checks. Patient names/labels are not copied onto ops-board outputs.
- **Prohibited:** Browser scraping, generic SQL execution, wildcard OAuth scopes, consumer AI uploads with PHI.
