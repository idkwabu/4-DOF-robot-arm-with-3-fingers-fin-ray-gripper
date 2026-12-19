# `docs/` — technical documents and reports

Project documentation that is more detailed than the top-level README.

## Files

| File | Purpose |
|---|---|
| `Algorithms.md` | Maintainer-facing report of the math and algorithms used across the project (kinematics, IK modes, interpolation, pick/place planning, language parsing, control mappings, bridge protocol, verification/training workflows). |
| `KINEMATICS_FK_IK.txt` | Focused FK/IK derivation note for the current arm/gripper model. |
| `Dum-E_Technical_Overview.docx` | Generated technical overview document. |
| `DUM_E_4DOF_Tai_lieu_ky_thuat.docx` | Vietnamese technical document (legacy/naming reflects earlier project stage). |
| `generate_technical_overview.py` | Script that generates figures and assembles the technical overview Word document. |

## Regenerating the Word overview

```powershell
.\.venv\Scripts\python.exe -m pip install python-docx matplotlib
.\.venv\Scripts\python.exe docs\generate_technical_overview.py
```

The generator renders figures in memory and writes the `.docx` output under `docs/`.
