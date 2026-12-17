# AI Scientific Discovery Agent

An AI-assisted research loop: it finds real papers, proposes a testable hypothesis, plans an experiment, and then actually runs two comparable image-classification experiments and reports the numbers Python measured.

The fixed question it works on: *"Can image enhancement improve crop disease classification using a lightweight CNN?"*

- **Experiment A:** MobileNetV3 on deliberately degraded images, no enhancement.
- **Experiment B:** the same degraded images after enhancement (CLAHE by default).

AI suggestions and measured results are kept apart everywhere. The LLM never computes or edits a metric.

![Discovery Agent: literature search to an indexed corpus](docs/demo.gif)

*Live capture of pages 1 and 2 on 17 December 2026: OpenAlex search, open-access PDF download, text extraction, chunking and FAISS indexing, then the paper list with per-paper chunk counts. The 40-second run is time-lapsed. No Groq key was set in that session, so the LLM pages stay disabled and the banner says so.*

## Pipeline

1. **Paper search** - queries OpenAlex, dedupes results, downloads only PDFs whose bytes are verified to be a PDF (`agents/paper_search.py`).
2. **PDF processing** - text per page with PyMuPDF; scanned PDFs are flagged `needs_ocr`, broken ones are recorded and skipped (`agents/pdf_processor.py`).
3. **Chunking and retrieval** - overlapping chunks with paper id and page number, embedded with Sentence-Transformers, searched with a FAISS index (`agents/text_chunker.py`, `embedding.py`, `vector_store.py`).
4. **Paper analysis** - each claim is extracted from retrieved passages, with paper id, page and quote (`agents/paper_analysis.py`).
5. **Gap and hypothesis** - cross-paper comparison produces a *potential* gap and a falsifiable hypothesis with its rejection conditions (`agents/gap_detection.py`, `hypothesis.py`).
6. **Experiment planning** - the LLM proposes a JSON config from a whitelist; values are validated, and no generated code is ever executed (`agents/experiment_planner.py`).
7. **Human approval** - the runner refuses to start unless the plan is explicitly approved (`app.py` page 5, `experiment/runner.py`).
8. **Two real experiments** - same split, same degraded images, same architecture and seed for A and B (`experiment/`).
9. **Interpretation** - the LLM reads the Python-computed facts and comments on them; without a key it falls back to a labelled rule-based summary (`agents/result_analysis.py`).

## Results

One run, 15 November 2026, on PlantVillage tomato images:

| Arm | Test-set score |
|---|---|
| A - degraded images, no enhancement | 55% |
| B - same degraded images + CLAHE | 50% |

Setup for that run: 400 PlantVillage tomato images, MobileNetV3-Small with a frozen backbone, 3 epochs, the same split and the same degraded images for both arms. `experiment/evaluation.py` records accuracy, macro precision, macro recall, macro F1 and inference time, all computed with scikit-learn; the LLM never touches them. The run's own `results/` folder is not committed here, so the two scores above are reported without a metric label rather than guessed at.

What this does and does not show: at 400 images and 3 epochs a 5-point gap is within noise, so this single run does not support the hypothesis that CLAHE improves classification. It is one small run on one dataset. A real answer needs more images, more epochs and several seeds. The repo is built to make that run reproducible, not to claim a result it does not have.

## Tech stack

| Layer | Used |
|---|---|
| UI | Streamlit (6 pages) |
| LLM | Groq official SDK, model set by environment variable (no model name hardcoded) |
| Literature | OpenAlex REST API, PyMuPDF for PDF text |
| Retrieval | Sentence-Transformers (`all-MiniLM-L6-v2` default), FAISS |
| Vision | PyTorch, torchvision MobileNetV3-Small transfer learning, OpenCV for CLAHE/gamma/histogram enhancement |
| Metrics | scikit-learn, pandas, matplotlib, plotly |
| Config | python-dotenv, JSON schemas in `examples/` |
| Tests | pytest |

## Install

Python 3.10+ is recommended.

```bash
cd ai-scientific-discovery
python -m venv .venv
# Windows:  .venv\Scripts\activate        macOS/Linux:  source .venv/bin/activate
pip install -r requirements.txt
```

`torch` is large. For CPU only on Windows/Linux you can first run:

```bash
pip install torch torchvision --index-url https://download.pytorch.org/whl/cpu
```

## Configure Groq

1. Create a key at https://console.groq.com/keys.
2. Pick a model available to your account at https://console.groq.com/docs/models (model names change, so none is hardcoded).
3. `cp .env.example .env` (Windows: `copy .env.example .env`) and set:

```
GROQ_API_KEY=your_api_key
GROQ_MODEL=the_model_id_you_chose
```

Optional: `OPENALEX_MAILTO=you@example.com` for more reliable OpenAlex access. Never commit `.env` - it is already in `.gitignore`.

Without Groq the app still does paper retrieval, PDF/RAG processing and both experiments; only the LLM steps are disabled.

## Get the PlantVillage dataset

Any copy with one folder per class works, for example the Kaggle "PlantVillage Dataset" (https://www.kaggle.com/datasets/abdallahalidev/plantvillage-dataset, use the `color` folder; `grayscale` and `segmented` are ignored). It is about 1 GB, so you may copy only the 4 tomato class folders. Place it so it looks like:

```
data/dataset/
  Tomato___Early_blight/*.jpg
  Tomato___Late_blight/*.jpg
  Tomato___Leaf_Mold/*.jpg
  Tomato___healthy/*.jpg
  ... (other classes are fine; extra nesting like data/dataset/color/ is detected)
```

The default subset is those 4 tomato classes. Any 3-5 classes can be chosen on page 5 or in the plan JSON. A missing class produces an error listing the available class names.

## Run

```bash
streamlit run app.py
```

Work through the pages in order: Research Question, Literature Search, Paper Analysis, Research Gap and Hypothesis, Experiment Planner (review, tick the approval box, run), Experiment Results.

To run only the experiments, with no Streamlit and no Groq key:

```bash
python run_experiments.py
```

It uses the plan saved on page 5 if there is one, otherwise the default plan. Running it counts as approval. Outputs land in `results/`: `experiment_results.json/.csv`, `chart_*.png`, `confusion_matrix_*.png`, `checkpoints/`.

## Screenshots

| Research question and run controls | Literature search, one paper expanded |
|---|---|
| ![Research question page](docs/screenshot-research-question.png) | ![Literature search page](docs/screenshot-literature-search.png) |

Both are stills from the same live run as the GIF above, not mockups.

## Tests

```bash
python -m pytest -q tests
```

The tests need no internet and no Groq key: the LLM is replaced by a scripted fake that checks the validation logic, RAG tests use a hashing embedder, and the experiment test uses a tiny synthetic image set with randomly initialised weights.

## Training is too heavy? Use free Colab

Default settings (4 classes x 300 images, 5 epochs, frozen backbone, 224 px) take several minutes on a laptop CPU. If that is too slow, lower `max_images_per_class`, `epochs` or `img_size` on page 5, or use Colab:

1. Clone this repo in Colab, or upload the project without `data/dataset`.
2. Put the PlantVillage class folders for your chosen classes into `data/dataset` (a Drive mount works).
3. Set Runtime to GPU, then:

```python
!pip install -q -r requirements.txt
!python run_experiments.py
```

4. Copy the `results/` folder back and open the Experiment Results page, or run Streamlit locally with the pulled results.

Inference times are hardware-specific and are recorded with the device in the results.

## Project layout

```
STEP_BY_STEP.md              beginner guide (zero to running, demo, common errors)
app.py                       Streamlit UI (6 pages)
run_experiments.py           run Experiment A and B from the terminal (no UI)
config.py                    paths, env settings, fixed research question
agents/                      literature, RAG, Groq analysis, gap, hypothesis, planning, result critic
experiment/                  dataset, degradation, enhancement, model, training, evaluation, runner
examples/                    JSON schemas and the default experiment plan (placeholders, not results)
reports/project_specification.md   design decisions, integrity rules, known limitations
tests/
data/papers, data/dataset, results/   empty by default, contents git-ignored
```

## Behaviour on problems

Missing Groq key or invalid model: clear message, LLM steps disabled. OpenAlex failure: retried, then an error is shown. Paywalled or blocked PDF: marked failed/unavailable and analysis uses the abstract only, labelled as such. Scanned PDF: `needs_ocr`. Corrupted PDF: error recorded for that paper only. Missing dataset or classes, invalid plan values, or a training failure: descriptive errors. The runner refuses to start without explicit approval.

## Scientific integrity rules

1. The LLM never computes or edits metrics; it only reads results saved by Python.
2. Every literature claim carries a paper id, and a page and quote when full text was available. Unknown fields are "Not found".
3. A PDF is reported available only after the downloaded bytes are verified to be a PDF.
4. Gaps are "potential" and never claim novelty or absence of prior work.
5. A and B share split, class distribution, architecture, hyperparameters, evaluation protocol and seed.
6. No leakage: the split is made before any processing, degradation and enhancement are per-image and fit nothing, model selection uses validation only, the test set is evaluated once.
7. Degradation of an image depends only on (seed, file name).

## What is verified and what is not

The two-arm experiment path has been run end to end, and that run is where the scores above come from. Everything except live Groq calls has been exercised. Live Groq output quality (analysis, gap, hypothesis, interpretation) depends on the model you choose and has not been verified with a real key. See `reports/project_specification.md` for the design and its known limitations.
