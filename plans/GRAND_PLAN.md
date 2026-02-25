# Marine P&ID Digitization — Grand Plan

## Project Goal

Convert marine P&ID drawings (PDF) into a fully queryable graph database with a REST API interface.

---

## Sub-Plan Status

| Plan | Phase | Status | Started | Completed | % Done |
|------|-------|--------|---------|-----------|--------|
| [PLAN A](files/PLAN_A_environment_setup.md) | Environment Setup | DONE | 2026-02-25 | 2026-02-25 | 100% |
| [PLAN B](files/PLAN_B_image_processing.md) | PDF/Image Processing & Tiling | DONE | 2026-02-25 | 2026-02-25 | 100% |
| [PLAN C](files/PLAN_C_annotation.md) | Dataset Annotation & Labeling | PAUSED | — | — | 0% |
| [PLAN D](files/PLAN_D_training.md) | YOLOv8 Model Training | NOT STARTED | — | — | 0% |
| [PLAN E](files/PLAN_E_ocr.md) | OCR Text Extraction | NOT STARTED | — | — | 0% |
| [PLAN F](files/PLAN_F_connections.md) | Connection Detection | NOT STARTED | — | — | 0% |
| [PLAN G](files/PLAN_G_database.md) | Database Design & Storage | NOT STARTED | — | — | 0% |
| [PLAN H](files/PLAN_H_patterns.md) | Pattern Recognition | NOT STARTED | — | — | 0% |
| [PLAN I](files/PLAN_I_orchestrator.md) | Pipeline Orchestrator | NOT STARTED | — | — | 0% |
| [PLAN J](files/PLAN_J_api.md) | API & Query Interface | NOT STARTED | — | — | 0% |
| [PLAN K](files/PLAN_K_testing.md) | Testing & Validation | NOT STARTED | — | — | 0% |

---

## Current Focus

**PLAN B** — DONE. Next: PLAN C (Dataset Annotation & Labeling)

---

## Dependency Map

```
PLAN A (Environment)
  └── PLAN B (Image Processing)
        └── PLAN C (Annotation)
              └── PLAN D (Training)
                    ├── PLAN E (OCR)         ← runs in parallel with F after D
                    └── PLAN F (Connections) ← runs in parallel with E after D
                          └── PLAN G (Database) ← needs E + F outputs
                                └── PLAN H (Patterns)
                                      └── PLAN I (Orchestrator) ← integrates A–H
                                            └── PLAN J (API)
                                                  └── PLAN K (Testing)
```

Plans E and F can run concurrently once Plan D is complete.
Plan K runs alongside and after Plan J, but tests can be written from Plan A onward.
