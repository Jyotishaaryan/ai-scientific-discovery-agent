# AI Scientific Discovery Agent - Step by Step Guide

For a beginner on a **Windows laptop** with **VS Code**. Free **Google Colab** is the backup if your laptop is too slow.

**What the project does, in one line:** it finds real papers on one fixed question, reads them with an AI (Groq), proposes a research gap and hypothesis, and then, only after you click approve, trains two small image models and measures whether image enhancement helped.

> **The fixed question:** "Can image enhancement improve crop disease classification using a lightweight CNN?"
> **Experiment A:** MobileNetV3 on degraded (dark, blurry, noisy) leaf images.
> **Experiment B:** the same degraded images after enhancement (CLAHE), same model, same settings.

---

## Part 1 - One-time setup (about 30 minutes)

### Step 1. Install the tools

1. **Python 3.10, 3.11 or 3.12** from https://www.python.org/downloads/ . On the first installer screen, tick **"Add python.exe to PATH"**. (Python 3.13 or newer can fail on some packages. If you already have it, install 3.11 next to it.)
2. **VS Code** from https://code.visualstudio.com/ and its **Python** extension.
3. Check in a terminal (VS Code: menu Terminal > New Terminal):
```powershell
python --version
```
You should see 3.10, 3.11 or 3.12. If Windows says "Python was not found", reinstall and tick the PATH box, or try `py --version`.

### Step 2. Unzip the project and open it

1. Unzip `ai-scientific-discovery.zip` to a short path with no OneDrive, for example `C:\projects\ai-scientific-discovery`.
2. In VS Code: **File > Open Folder** and choose that `ai-scientific-discovery` folder (the one that contains `app.py`).
3. Open a terminal inside VS Code (**Terminal > New Terminal**). It should show a path ending in `ai-scientific-discovery`.

### Step 3. Make a virtual environment and install packages

A virtual environment is a private box of packages for this project only.

```powershell
python -m venv .venv
.venv\Scripts\activate
```
Your prompt now starts with `(.venv)`. If PowerShell blocks activation ("running scripts is disabled"), run this once and try again:
```powershell
Set-ExecutionPolicy -Scope CurrentUser RemoteSigned
```

Install PyTorch first, the small CPU version (saves about 2 GB and avoids most Windows problems), then everything else:
```powershell
python -m pip install --upgrade pip
pip install torch torchvision --index-url https://download.pytorch.org/whl/cpu
pip install -r requirements.txt
```
This takes 5 to 15 minutes. If VS Code asks which Python interpreter to use, pick the one inside `.venv`.

### Step 4. Get a free Groq API key

1. Go to https://console.groq.com and sign up (free).
2. Open **API Keys** (https://console.groq.com/keys), click **Create API Key**, name it, and copy it. It starts with `gsk_`. You only see it once.
3. Pick a model name at https://console.groq.com/docs/models . Copy the **model ID** exactly as written, for example `llama-3.3-70b-versatile`. Model names change over time, so check the page. If a model stops working later, pick another from that page.

### Step 5. Create the `.env` file

```powershell
copy .env.example .env
```
Open `.env` in VS Code and fill in:
```
GROQ_API_KEY=gsk_your_real_key_here
GROQ_MODEL=the_model_id_you_copied
OPENALEX_MAILTO=your_email@example.com
```
- No quotes, no spaces around `=`.
- `OPENALEX_MAILTO` is optional but makes paper search more reliable. Use your college email.
- Never share `.env` or upload it to GitHub. The project already ignores it in git.

### Step 6. Download the PlantVillage dataset from Kaggle

1. Make a free account at https://www.kaggle.com .
2. Open https://www.kaggle.com/datasets/abdallahalidev/plantvillage-dataset and click **Download**. It is about 1 GB.
3. Unzip it. Inside you will find a folder with three versions: `color`, `grayscale`, `segmented`. **Use `color` only.**
4. Open `color`. Copy these **4 class folders** into the project's `data\dataset` folder:
   - `Tomato___Early_blight`
   - `Tomato___Late_blight`
   - `Tomato___Leaf_Mold`
   - `Tomato___healthy`

The result must look like this (each folder holds the `.jpg` leaf photos directly):
```
ai-scientific-discovery\
  data\
    dataset\
      Tomato___Early_blight\   (many .jpg files)
      Tomato___Late_blight\
      Tomato___Leaf_Mold\
      Tomato___healthy\
```
Copying the whole `color` folder also works, because the app finds the class folders even inside extra folders. You can use other classes too (any 3 to 5). The class names must match the folder names exactly.

### Step 7. Check everything works (optional, 10 seconds)

```powershell
python -m pytest -q tests
```
You should see `43 passed`. This needs no internet, no Groq key and no dataset.

---

## Part 2 - Run the app

```powershell
streamlit run app.py
```
Your browser opens at http://localhost:8501 . To stop it, click the terminal and press **Ctrl+C**. Next time, only do `.venv\Scripts\activate` and `streamlit run app.py`.

The first run of the literature step downloads a small embedding model (about 90 MB), so it needs internet and takes a minute. The first training run downloads the MobileNetV3 weights (about 10 MB) once.

### The 6 pages (left sidebar)

| Page | What it does | What you click |
|---|---|---|
| **1. Research Question** | Shows the fixed question. Searches OpenAlex for real papers, downloads the open-access PDFs, extracts text, splits it into chunks and builds a FAISS search index. | Move the slider (5-10 papers, 8 is good), click **Start Research**. Wait 1-3 minutes. |
| **2. Literature Search** | Lists the papers found, with authors, links, abstract, and whether the PDF was downloaded and processed. Some papers have no free PDF, which is normal. | Open each expander to read. Nothing to run. |
| **3. Paper Analysis** | Groq reads the most relevant passages of each paper and fills a fixed form (problem, dataset, model, preprocessing, metrics, results, limitations). It shows the quotes it relied on. Papers without a PDF are analysed from the abstract and marked "abstract only". | Click **Analyse papers with Groq**. Takes 1-3 minutes. Needs your Groq key. |
| **4. Research Gap & Hypothesis** | Groq compares the analysed papers and suggests one potential gap, then turns it into a testable hypothesis. These are AI suggestions (blue label), not facts. | Click **Detect potential research gap**, then **Generate hypothesis**. |
| **5. Experiment Planner** | Shows the plan for Experiment A and B. You can change classes, images per class, epochs, batch size, image size, enhancement type. Nothing runs until you tick the approval box. | Check "Dataset found". Click **Validate & save plan**. Tick the approval box. Click **Approve & run experiments**. |
| **6. Experiment Results** | Shows measured accuracy, precision, recall, F1, inference time, charts, confusion matrices and training history for A and B. Then an interpretation. | Click **Interpret with Groq** (AI reading of the numbers) or **Rule-based summary (no LLM)**. |

Colour labels: **blue = AI-generated suggestion**, **green = measured by Python from real predictions**. The AI never computes the metrics.

### A 5-minute demo (what to click)

Do pages 1 to 4 once before the demo so the data is ready (they are saved as files and survive restarts).

1. **Page 1:** say the fixed question. Show that it fetched real papers.
2. **Page 2:** open one paper, point to the DOI link and the "PDF downloaded / indexed" status.
3. **Page 3:** open one analysis. Show the evidence quotes with page numbers. Say: "every claim points to a passage in the paper; missing info says Not found".
4. **Page 4:** show the gap and hypothesis. Say: "this is labelled as an AI suggestion, not proven".
5. **Page 5:** show the two configurations. Say: "same data split, same model, same seed; the only difference is enhancement". Tick approval and run. For a live demo use small settings so it finishes in a few minutes: 100 images per class, 3 epochs, image size 160.
6. **Page 6:** show the accuracy chart and the table (B minus A row). Click **Interpret with Groq**. Say: "this is one seed and a small test set, so small differences can be noise".

If the experiment takes too long on stage, run it before the demo and just open page 6.

### The pipeline in plain words (for your viva)

1. OpenAlex returns papers for the question. PDFs are downloaded only if the file really is a PDF.
2. PyMuPDF extracts the text page by page. Scanned PDFs are marked "needs OCR".
3. The text is cut into overlapping chunks of about 900 characters. Each chunk remembers its paper and page.
4. Sentence-Transformers (all-MiniLM-L6-v2) turns chunks into vectors. FAISS finds the chunks closest in meaning to a question. This is **RAG** (retrieval-augmented generation).
5. Groq is given only those chunks and must answer in a fixed JSON form. Quotes are checked against the real text.
6. The experiment plan is a JSON file of allowed values. The AI cannot write code. A human must approve.
7. Images are degraded the same way for A and B (lower contrast, blur, noise, fixed by seed). For B, CLAHE is applied after degradation.
8. MobileNetV3-small is trained with the same settings for A and B. The best epoch is chosen on the validation set. The test set is used once at the end.
9. scikit-learn computes accuracy, macro precision, recall and F1. Inference time is measured at batch size 1 on CPU.

---

## Part 3 - If you see this error, do this

### 1. "Groq is not configured (missing GROQ_API_KEY ...)" yellow banner
The `.env` file is missing, in the wrong folder, or has empty values.

- `.env` must sit next to `app.py` (not inside another folder, and not named `.env.txt`). In File Explorer turn on **View > Show > File name extensions** to check.
- No quotes or spaces: `GROQ_API_KEY=gsk_abc...`
- Save the file, then **stop Streamlit (Ctrl+C) and start it again**. It reads `.env` only at startup.

### 2. "Groq rejected the API key" or "Groq rejected the model"

- Key: create a new key at https://console.groq.com/keys and paste it again.
- Model: the name is wrong or retired. Copy a current model ID from https://console.groq.com/docs/models and update `GROQ_MODEL`. Restart.
- "Groq rate limit reached": wait one minute and click again. The free tier has limits.

### 3. "Dataset folder not found" or "No class folders with images found" or "Classes not found in dataset"

- The class folders must be inside `data\dataset` and contain `.jpg` files directly.
- Class names must match exactly, including capitals and the three underscores: `Tomato___Late_blight`.
- The error message lists the available class names. On page 5, pick classes from the dropdown instead of typing.
- A class needs at least 20 images, and you must choose 3 to 5 classes.

### 4. `pip install` fails on Windows (torch, faiss-cpu, or "Microsoft Visual C++ 14.0 is required")

- Check `python --version` is 3.10 to 3.12. Python 3.13 and newer often have no ready-made packages yet.
- Make sure the venv is active (prompt shows `(.venv)`) and run `python -m pip install --upgrade pip`.
- Install torch separately first with the CPU command in Step 3, then `pip install -r requirements.txt` again.
- Still stuck on one package? Install it alone to see its error: `pip install faiss-cpu`. If it fails, you are almost certainly on an unsupported Python version.
- Last resort: use Colab (Part 4). Everything installs there without trouble.

### 5. `ModuleNotFoundError: No module named 'streamlit'` (or torch, faiss, cv2...)
The venv is not active, or VS Code uses a different Python. Run `.venv\Scripts\activate`, then `pip install -r requirements.txt`. Always start the app with `streamlit run app.py` from inside the venv.

### 6. "Could not load embedding model" or "Could not download pretrained MobileNetV3 weights"
These need internet once (embedding model about 90 MB, weights about 10 MB). Connect, turn off VPN or college proxy if it blocks downloads, and retry. After the first success they are cached and work offline. For the weights only, you can untick "ImageNet-pretrained weights" on page 5, but accuracy will be lower.

### 7. "OpenAlex request failed" or no papers have a PDF

- OpenAlex may be busy. Wait a minute and click **Start Research** again. Add `OPENALEX_MAILTO=your_email` in `.env`.
- Many papers have no free PDF ("No open-access PDF listed", or "URL did not return a PDF"). This is normal. They are analysed from the abstract only and labelled so.

### 8. Training is very slow, freezes the page, or Colab says "out of memory" / "session crashed"

- On page 5 lower the settings: **Max images / class** to 100, **Epochs** to 3, **Image size** to 128, **Batch size** to 16. Keep "Freeze backbone" ticked (it is faster). Click **Validate & save plan** again.
- On a laptop the default (4 classes x 300 images, 5 epochs, 224 px) takes several minutes. Do not close the terminal or the browser tab while it runs.
- Close other heavy programs (Chrome tabs, games).
- On Colab: Runtime > Change runtime type > **T4 GPU**. If RAM still runs out, lower images per class and image size as above. Restart the session (Runtime > Restart session) and run again.

### 9. "Loss became NaN/inf"
Lower the learning rate on page 5 (try 0.0005), save the plan and run again.

### 10. Page 6 says "No results yet", or old results are shown
Results exist only after you run the experiments on page 5 (or `python run_experiments.py`). Check the `results\` folder for `experiment_results.json`. To start fresh, delete the files inside `results\` (keep `.gitkeep`) and the `data\papers\papers.json` file.

### 11. The page looks stuck after clicking a button
Streamlit shows "Running..." at the top right while it works. Watch the terminal for messages. Do not click other pages during long steps. If the browser shows "Connection error", the terminal process stopped. Start `streamlit run app.py` again; your saved data is still there.

---

## Part 4 - Using free Colab when your laptop is too slow

Colab only needs to do the **experiments** (training). Paper steps (pages 1 to 4) are light and can stay on your laptop.

1. Zip your project folder **without** `data\dataset` and without `.venv`. Make a smaller zip of just your 4 class folders (for example 4 x 300 images) named `dataset.zip`.
2. Go to https://colab.research.google.com > **New notebook**. Runtime > Change runtime type > **T4 GPU**.
3. Click the folder icon on the left and upload both zips. Then run these cells:

```python
!unzip -q ai-scientific-discovery.zip
%cd ai-scientific-discovery
!unzip -q ../dataset.zip -d data/dataset
!pip install -q -r requirements.txt
```
If you see the class folders directly inside `data/dataset`, you are good. Check with `!ls data/dataset`. If they are in one extra folder, that also works.

4. (Optional) To use your saved plan from page 5, upload your `results/experiment_plan.json` into the `results` folder of the notebook. Otherwise the default plan is used.
5. Run the experiments:
```python
!python run_experiments.py
```
6. Zip and download the results:
```python
!zip -qr results.zip results
from google.colab import files
files.download("results.zip")
```
7. On your laptop, unzip `results.zip` into the project folder so the files land in `results\`. Run `streamlit run app.py` and open page 6.

Notes: Colab times out after a while, so work in one sitting. Inference times measured on Colab belong to Colab hardware. The device name is saved in the results.

---

## Part 5 - Honest limits (say these in your viva before they ask)

- One seed and a small test set. One test image is worth about 0.4 percentage points of accuracy for 4 classes x 300 images, so tiny differences between A and B can be noise. The rule-based summary calls differences under about two test errors "inconclusive".
- The degradation is heavy and synthetic. It is not a real phone camera.
- PlantVillage photos are clean lab images on plain backgrounds. Real field accuracy would be lower.
- One model, one dataset, one enhancement method (CLAHE by default).
- AI output (analysis, gap, hypothesis, interpretation) depends on the Groq model and can be wrong. That is why quotes and "Not found" are enforced and everything is labelled.
- If B is not better than A, that is a valid result. Report it as is.

## Quick reference

```powershell
# every time you come back
cd C:\projects\ai-scientific-discovery
.venv\Scripts\activate
streamlit run app.py

# run tests
python -m pytest -q tests

# run only the experiments, no browser
python run_experiments.py
```

Files: `.env` (your keys), `data\dataset` (leaf images), `data\papers` (papers and search index), `results` (plan, metrics, charts), `reports\project_specification.md` (design details).
