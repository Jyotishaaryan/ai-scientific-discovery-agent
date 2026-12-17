# Project Specification: AI Scientific Discovery Agent

## Purpose
A student research prototype that connects literature analysis with real machine-learning experimentation. It must always keep **AI-generated suggestions** (gaps, hypotheses, plans, interpretations) separate from **experimentally verified results** (metrics computed by Python).

## Fixed research question
"Can image enhancement improve crop disease classification using a lightweight CNN?"

## Fixed decisions
| Item | Decision |
|---|---|
| Dataset | PlantVillage, subset of 3-5 classes (default: 4 tomato classes) |
| Baseline | MobileNetV3 (small), no enhancement, on degraded images |
| Proposed | Same model, same degraded images, with enhancement (default CLAHE) |
| Metrics | Accuracy, macro precision, macro recall, macro F1, inference time |
| Frontend | Streamlit |
| Paper source | OpenAlex |
| LLM | Groq (official SDK; key and model from environment) |
| Scope limit | One dataset, exactly two experiment configurations |

## Workflow and modules
| Step | Module | Role |
|---|---|---|
| Paper retrieval | `agents/paper_search.py` | OpenAlex query, metadata JSON, dedupe, verified PDF download |
| PDF extraction | `agents/pdf_processor.py` | PyMuPDF text by page, detects scanned PDFs (OCR needed) and corrupted files |
| Chunking | `agents/text_chunker.py` | Overlapping chunks with paper id and page |
| Embeddings | `agents/embedding.py` | Sentence-Transformers (all-MiniLM-L6-v2 by default) |
| Vector search | `agents/vector_store.py` | FAISS index, save/load, per-paper search, corpus builder |
| LLM access | `agents/llm_client.py` | Groq wrapper, readable errors, JSON parsing |
| Paper analysis | `agents/paper_analysis.py` | RAG evidence + schema extraction, evidence validation |
| Gap detection | `agents/gap_detection.py` | Cross-paper comparison, cited potential gap, `results/research_gap.json` |
| Hypothesis | `agents/hypothesis.py` | Falsifiable hypothesis with rejection conditions |
| Planning | `agents/experiment_planner.py` | Whitelisted, validated JSON config. No LLM code execution |
| Human approval | `app.py` page 5, `experiment/runner.py` | Runner refuses to run unless `approved=True` |
| Data | `experiment/dataset_loader.py` | Class selection, stratified split, in-memory image arrays |
| Degradation | `experiment/preprocessing.py` | Seeded low-light + blur + noise pipeline, identical for A and B |
| Enhancement | `experiment/image_enhancement.py` | CLAHE (default), gamma, histogram equalisation |
| Model/Training | `experiment/model.py`, `trainer.py` | MobileNetV3 transfer learning, best-validation checkpoint |
| Evaluation | `experiment/evaluation.py` | scikit-learn metrics, timing, charts, confusion matrices |
| Orchestration | `experiment/runner.py` | Runs A then B, writes JSON/CSV/charts |
| Interpretation | `agents/result_analysis.py` | LLM critic on Python-computed facts, with a rule-based fallback |

## Scientific integrity rules
1. The LLM never computes or edits metrics; it only reads results saved by Python.
2. Every literature claim carries a paper id (and a page + quote when full text was available). Unknown fields are "Not found".
3. A PDF is reported as available only after the downloaded bytes are verified to be a PDF.
4. Gaps are "potential" and never claim novelty or absence of prior work.
5. A and B share split, class distribution, architecture, hyperparameters, evaluation protocol and seed.
6. No leakage: the split is made before any processing; degradation and enhancement are per-image and fit nothing; model selection uses validation only; the test set is evaluated once.
7. Degradation of an image depends only on (seed, file name).

## Degradation pipeline
Per image, parameters sampled from the configured ranges: (1) contrast x alpha and brightness shift, (2) Gaussian blur sigma, (3) additive Gaussian noise. Defaults are in `experiment/preprocessing.py`.

## Inference time protocol
CPU, batch size 1, 1 torch thread (configurable), 10 warm-up runs, 100 timed runs over degraded test images. Reported both for the model alone and for the full pipeline (enhancement + normalisation + model).

## Known limitations
- Single seed and a small test set by default, so small differences are not conclusive.
- Scanned PDFs are reported, not OCR'd.
- Open-access PDFs are only sometimes retrievable; otherwise analysis uses the abstract and says so.
- Only one enhancement is compared at a time (CLAHE by default); no other datasets or models by design.
