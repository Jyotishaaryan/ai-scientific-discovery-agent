"""AI Scientific Discovery Agent - Streamlit interface (6 pages).

Run:  streamlit run app.py
Every page reads/writes the JSON files in data/papers and results/, so you can stop and
resume at any step. AI-generated suggestions and measured results are labelled separately.
"""
import json
from pathlib import Path

import pandas as pd
import streamlit as st

import config
from agents import experiment_planner as ep
from agents import gap_detection, hypothesis as hyp, llm_client, paper_analysis, paper_search, result_analysis
from agents.vector_store import VectorStore, build_corpus
from experiment import dataset_loader as dl
from experiment.runner import ApprovalError, run_experiments

st.set_page_config(page_title="AI Scientific Discovery Agent", page_icon="🔬", layout="wide")
config.ensure_dirs()

PAGES = ["1. Research Question", "2. Literature Search", "3. Paper Analysis", "4. Research Gap & Hypothesis",
         "5. Experiment Planner", "6. Experiment Results"]


def read_json(path):
    path = Path(path)
    if path.exists():
        try:
            return json.loads(path.read_text(encoding="utf-8"))
        except json.JSONDecodeError:
            return None
    return None


def get_vs():
    if "vs" not in st.session_state:
        try:
            st.session_state.vs = VectorStore.load(config.INDEX_DIR)
        except Exception:
            st.session_state.vs = None
    return st.session_state.vs


def llm_banner():
    s = llm_client.llm_status()
    if not s["ready"]:
        missing = [n for n, ok in (("GROQ_API_KEY", s["has_key"]), ("GROQ_MODEL", s["has_model"])) if not ok]
        st.warning(f"Groq is not configured (missing {', '.join(missing)}). Add them to `.env` and restart. Steps that need the LLM are disabled.")
    return s["ready"]


st.sidebar.title("🔬 Discovery Agent")
page = st.sidebar.radio("Step", PAGES, label_visibility="collapsed")
st.sidebar.caption("🟦 AI-generated suggestion  |  🟩 Experimentally measured result")

# ---------------------------------------------------------------- Page 1
if page == PAGES[0]:
    st.title("AI Scientific Discovery Agent")
    st.write("Connects literature analysis with real machine-learning experiments. "
             "AI suggestions are always labelled separately from measured results.")
    q = st.text_input("Research question (fixed for this project)", value=config.RESEARCH_QUESTION)
    if q.strip() != config.RESEARCH_QUESTION:
        st.info("This MVP is fixed to the research question above; it will be used instead.")
    n = st.slider("Number of papers", 5, 10, 8)
    if st.button("Start Research", type="primary"):
        with st.status("Searching OpenAlex and processing papers...", expanded=True) as status:
            try:
                papers = paper_search.search_papers(config.RESEARCH_QUESTION, n)
                st.write(f"Found {len(papers)} papers. Downloading open-access PDFs...")
                paper_search.download_all(papers)
                st.write("Extracting text, chunking, embedding and indexing (first run downloads the embedding model)...")
                vs, papers = build_corpus(papers)
                if vs:
                    vs.save(config.INDEX_DIR)
                st.session_state.vs = vs
                paper_search.save_papers(papers)
                for f in (config.ANALYSIS_JSON, config.GAP_JSON, config.HYPOTHESIS_JSON):
                    f.unlink(missing_ok=True)  # new research question run: old downstream outputs are stale
                status.update(label="Literature step complete", state="complete")
                st.success("Done. Open '2. Literature Search'.")
            except Exception as exc:
                status.update(label="Failed", state="error")
                st.error(f"{type(exc).__name__}: {exc}")
    llm_banner()

# ---------------------------------------------------------------- Page 2
elif page == PAGES[1]:
    st.header("Literature Search")
    papers = paper_search.load_papers()
    if not papers:
        st.info("No papers yet. Start on page 1.")
    for p in papers:
        with st.expander(f"{p['title']} ({p.get('year') or 'n.d.'})"):
            st.write("**Authors:** " + (", ".join(p["authors"][:8]) or "Not available"))
            links = [f"[DOI]({p['doi']})" if p.get("doi") else None, f"[Page]({p['landing_page_url']})" if p.get("landing_page_url") else None,
                     f"[OpenAlex]({p['openalex_id']})" if p.get("openalex_id") else None]
            st.write(" | ".join(l for l in links if l) or "No links")
            labels = {"downloaded": "✅ PDF downloaded", "no_open_pdf": "❌ No open-access PDF listed", "failed": "⚠️ PDF download failed", "not_attempted": "Not attempted"}
            st.write(f"**PDF:** {labels.get(p.get('pdf_status'), p.get('pdf_status'))}" + (f" - {p['pdf_error']}" if p.get("pdf_error") else ""))
            ps = p.get("processing_status", "metadata_only")
            st.write(f"**Processing:** {ps}" + (" (scanned PDF, OCR needed)" if ps == "needs_ocr" else "") + (f", {p['n_chunks']} chunks" if p.get("n_chunks") else ""))
            st.write("**Abstract:** " + p["abstract"])

# ---------------------------------------------------------------- Page 3
elif page == PAGES[2]:
    st.header("Paper Analysis")
    papers = paper_search.load_papers()
    ready = llm_banner()
    if not papers:
        st.info("Run the literature search first.")
    elif st.button("Analyse papers with Groq", type="primary", disabled=not ready):
        bar = st.progress(0.0, text="Starting...")
        try:
            results, vs = [], get_vs()
            for i, p in enumerate(papers):
                bar.progress(i / len(papers), text=f"Analysing {i + 1}/{len(papers)}: {p['title'][:60]}")
                results.extend(paper_analysis.analyze_all([p], vs))
            paper_analysis.save_analysis(results)
            bar.progress(1.0, text="Done")
        except llm_client.LLMError as exc:
            st.error(str(exc))
    analyses = paper_analysis.load_analysis()
    for a in analyses or []:
        with st.expander(f"{a['title']}  [{a.get('evidence_source', a.get('status'))}]"):
            if a.get("status") != "analyzed":
                st.warning(f"{a.get('status')}: {a.get('reason')}")
                continue
            st.caption("🟦 AI-extracted from the paper passages below." + (" " + a["note"] if a.get("note") else ""))
            for f in paper_analysis.FIELDS:
                st.write(f"**{f.replace('_', ' ').capitalize()}:** {a.get(f)}")
            if a["evidence"]:
                st.write("**Supporting evidence**")
                for e in a["evidence"]:
                    flag = "" if e["quote_found_in_passage"] else " (quote not matched exactly)"
                    st.markdown(f"- *{e['field']}*, page {e['page']}: “{e['quote']}”{flag}")

# ---------------------------------------------------------------- Page 4
elif page == PAGES[3]:
    st.header("Research Gap & Hypothesis")
    ready = llm_banner()
    analyses = paper_analysis.load_analysis()
    if not analyses:
        st.info("Analyse the papers first (page 3).")
    else:
        c1, c2 = st.columns(2)
        if c1.button("Detect potential research gap", disabled=not ready):
            try:
                gap_detection.detect_gap(analyses)
            except llm_client.LLMError as exc:
                st.error(str(exc))
        gap = read_json(config.GAP_JSON)
        if c2.button("Generate hypothesis", disabled=not (ready and gap)):
            try:
                hyp.generate_hypothesis(gap)
            except llm_client.LLMError as exc:
                st.error(str(exc))
    gap, h = read_json(config.GAP_JSON), read_json(config.HYPOTHESIS_JSON)
    if gap:
        g = gap["potential_gap"]
        st.subheader("Potential research gap")
        st.caption("🟦 " + gap["label"])
        st.info(g["statement"])
        st.write(f"**Why evidence looks limited:** {g['why_evidence_is_limited']}")
        st.write(f"**Uncertainty:** {g['uncertainty']}  (confidence: {g['confidence']})")
        st.write("**Supporting papers:**")
        for p in g["supporting_papers"] or []:
            st.markdown(f"- {p['title']} (`{p['paper_id']}`)")
        for w in gap.get("warnings", []):
            st.warning(w)
        st.write(f"Compared {gap['n_papers_compared']} papers ({gap['n_full_text']} with full-text evidence, the rest abstract only).")
        with st.expander("Comparison details"):
            for k in ["common_approaches", "common_datasets", "frequent_models", "image_enhancement_techniques", "reported_limitations", "limited_evidence_areas", "unexplored_combinations"]:
                st.write(f"**{k.replace('_', ' ').capitalize()}:** " + "; ".join(gap.get(k, [])) if gap.get(k) else f"**{k.replace('_', ' ').capitalize()}:** Not found")
    if h:
        st.subheader("Hypothesis")
        st.caption("🟦 " + h["label"])
        st.success(h["statement"])
        for k in ["independent_variable", "dependent_variables", "baseline_configuration", "proposed_configuration", "expected_outcome", "experimental_method", "rejection_conditions"]:
            v = h[k]
            st.write(f"**{k.replace('_', ' ').capitalize()}:** " + (", ".join(map(str, v)) if isinstance(v, list) else str(v)))
        st.write("**Supporting papers:** " + (", ".join(p["title"] for p in h["supporting_papers"]) or "none cited"))

# ---------------------------------------------------------------- Page 5
elif page == PAGES[4]:
    st.header("Experiment Planner")
    st.write("Exactly two configurations run: **A** MobileNetV3 on degraded images (no enhancement) and **B** the same degraded images with enhancement.")
    plan = ep.load_plan() or ep.default_plan()
    ready = llm_client.llm_status()["ready"]
    if st.button("Ask Groq to propose parameters (optional)", disabled=not (ready and read_json(config.HYPOTHESIS_JSON))):
        try:
            classes = list(dl.list_classes(config.ROOT / "data" / "dataset").keys())
        except dl.DatasetError:
            classes = None
        plan = ep.plan_with_llm(read_json(config.HYPOTHESIS_JSON), read_json(config.GAP_JSON) or {}, classes)
        ep.save_plan(plan)
        if plan.get("warning"):
            st.warning(plan["warning"])
    try:
        available = sorted(dl.list_classes(config.ROOT / plan["dataset"]["root"]).keys())
        st.success(f"Dataset found: {len(available)} classes in {plan['dataset']['root']}")
    except dl.DatasetError as exc:
        available = None
        st.error(str(exc))
    with st.form("plan_form"):
        d, t, e = plan["dataset"], plan["training"], plan["enhancement"]
        if available:
            classes = st.multiselect("Classes (3-5)", available, default=[c for c in d["classes"] if c in available])
        else:
            classes = [c.strip() for c in st.text_area("Classes (one per line, 3-5)", "\n".join(d["classes"])).splitlines() if c.strip()]
        col = st.columns(4)
        max_img = col[0].number_input("Max images / class", 30, 2000, d["max_images_per_class"], 10)
        epochs = col[1].number_input("Epochs", 1, 50, t["epochs"])
        batch = col[2].number_input("Batch size", 4, 256, t["batch_size"])
        seed = col[3].number_input("Seed", 0, 10**6, t["seed"])
        col = st.columns(4)
        lr = col[0].number_input("Learning rate", 1e-6, 0.1, float(t["lr"]), format="%.5f")
        img = col[1].selectbox("Image size", [96, 128, 160, 224], index=[96, 128, 160, 224].index(t["img_size"]) if t["img_size"] in (96, 128, 160, 224) else 3)
        tech = col[2].selectbox("Enhancement", list(ep.ENH_TECHNIQUES), index=list(ep.ENH_TECHNIQUES).index(e["technique"]))
        pre = col[3].checkbox("ImageNet-pretrained weights", t["pretrained"])
        col = st.columns(2)
        clip = col[0].number_input("CLAHE clip limit", 0.5, 10.0, float(e.get("clip_limit", 2.0)))
        freeze = col[1].checkbox("Freeze backbone (train classifier head only; faster)", t["freeze_backbone"])
        saved = st.form_submit_button("Validate & save plan")
    new_plan = {**plan, "dataset": {**plan["dataset"], "classes": classes, "max_images_per_class": int(max_img)},
                "training": {**plan["training"], "epochs": int(epochs), "batch_size": int(batch), "seed": int(seed), "lr": lr, "img_size": int(img), "pretrained": pre, "freeze_backbone": freeze},
                "enhancement": {"technique": tech, "clip_limit": clip, "tile_grid": plan["enhancement"].get("tile_grid", 8)}}
    if saved:
        try:
            plan = ep.validate_plan(new_plan)
            ep.save_plan(plan)
            st.success("Plan validated and saved.")
        except ep.PlanError as exc:
            st.error(f"Invalid plan: {exc}")
    st.caption("Changed something above? Click **Validate & save plan** first. The runner uses the saved plan shown below.")
    st.subheader("Configurations")
    c1, c2 = st.columns(2)
    c1.markdown("**Experiment A - Baseline**"); c1.json({"model": "MobileNetV3-small", "input": "degraded images", "enhancement": "disabled"})
    c2.markdown("**Experiment B - Proposed**"); c2.json({"model": "MobileNetV3-small", "input": "same degraded images", "enhancement": plan["enhancement"]})
    with st.expander("Full plan JSON (what the runner will execute)"):
        st.json(plan)
    st.subheader("Human approval")
    st.warning("Training runs on your machine and may take several minutes (CPU) - use Colab/GPU for larger settings.")
    ok = st.checkbox("I have reviewed the plan above and approve running both experiments.")
    if st.button("Approve & run experiments", type="primary", disabled=not ok):
        try:
            validated = ep.validate_plan(ep.load_plan() or plan)
        except ep.PlanError as exc:
            st.error(f"Invalid plan: {exc}")
            validated = None
        if validated:
            ep.save_plan(validated)
            config.APPROVAL_JSON.write_text(json.dumps({"approved": True, "plan": validated}, indent=2), encoding="utf-8")
            log = st.empty(); lines = []
            def cb(msg):
                lines.append(msg); log.code("\n".join(lines[-12:]))
            with st.spinner("Running experiments..."):
                try:
                    run_experiments(validated, approved=True, progress_cb=cb)
                    st.success("Finished. Open '6. Experiment Results'.")
                except (dl.DatasetError, ep.PlanError, ApprovalError, RuntimeError) as exc:
                    st.error(f"{type(exc).__name__}: {exc}")

# ---------------------------------------------------------------- Page 6
else:
    st.header("Experiment Results")
    res = read_json(config.RESULTS_JSON)
    if not res:
        st.info("No results yet. Approve and run the experiments on page 5.")
    else:
        st.caption("🟩 " + res["provenance"])
        st.subheader("Actual metrics")
        df = pd.DataFrame(res["comparison"])
        st.dataframe(df.style.format({c: "{:.4f}" for c in df.columns[1:]}))
        st.caption("Precision/recall/F1 are macro-averaged. Inference time: batch size 1, CPU, after warm-up; 'pipeline' includes enhancement.")
        st.write(f"Images: {res['n_images']} | classes: {', '.join(res['class_names'])} | device: {res['device']} | seed: {res['plan']['training']['seed']}")
        cols = st.columns(3)
        for c, k in zip(cols, ("accuracy", "prf", "inference_time")):
            if Path(res["charts"][k]).exists():
                c.image(res["charts"][k])
        cols = st.columns(2)
        for c, k in zip(cols, ("confusion_A", "confusion_B")):
            if Path(res["charts"][k]).exists():
                c.image(res["charts"][k])
        with st.expander("Training history"):
            for tag in "AB":
                st.write(f"Experiment {tag} (best epoch {res[f'experiment_{tag}']['training']['best_epoch']})")
                st.dataframe(pd.DataFrame(res[f"experiment_{tag}"]["training"]["history"]))
        st.subheader("Interpretation")
        interp = read_json(config.INTERPRETATION_JSON)
        ready = llm_client.llm_status()["ready"]
        b1, b2 = st.columns(2)
        if b1.button("Interpret with Groq", disabled=not ready):
            interp = result_analysis.interpret_results(res, read_json(config.HYPOTHESIS_JSON), use_llm=True)
            if interp.get("llm_error"):
                st.error(interp["llm_error"])
        if b2.button("Rule-based summary (no LLM)"):
            interp = result_analysis.interpret_results(res, read_json(config.HYPOTHESIS_JSON), use_llm=False)
        if not ready:
            st.info("Set GROQ_API_KEY and GROQ_MODEL for the AI interpretation.")
        if interp:
            i = interp["interpretation"]
            st.caption("🟦 " + i.get("label", ""))
            for k in ["improved_accuracy", "improved_precision_recall_f1", "inference_time_change", "consistent_across_classes", "overfitting_signs"]:
                st.write(f"**{k.replace('_', ' ').capitalize()}:** {i.get(k)}")
            st.write(f"**Hypothesis supported:** {i.get('hypothesis_supported')} - {i.get('hypothesis_assessment')}")
            lim = i.get("limitations", [])
            st.write("**Limitations:** " + ("; ".join(lim) if isinstance(lim, list) else str(lim)))
            st.subheader("Suggested next experiment")
            nx = i.get("next_experiment", {})
            st.info(nx if isinstance(nx, str) else f"**{nx.get('question')}**\n\n{nx.get('change_to_make')}\n\n*Why:* {nx.get('why')}")
