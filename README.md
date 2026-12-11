# Hallucination detection via hidden states

Experimental phase of an FYP on **real-time hallucination interception in RAG**.
The idea: read an open-weight LLM's internals during one forward pass, score each
answer sentence for "is this supported by the document?", and hold back risky
sentences, with no external judge model and no repeated sampling.

Study guide (concepts, papers, demos, plan): [`docs/study-guide.html`](docs/study-guide.html)

## How the pieces fit

```
RAGTruth response ──► build_input ──► ONE forward pass (teacher-forced) ──► per-sentence features
 (prompt, answer,     chat template,     output_hidden_states=True          A uncertainty   (5)
  labelled spans)     char→token map     output_attentions=True             B hidden state  (d_model, per layer)
                                                                            C lookback ratio (layers × heads)
                                                                                    │
                       guardrail ◄── threshold (chosen on validation) ◄── logistic-regression probe
                  flag / remove / abstain
```

| Module | What it does |
|---|---|
| `src/hds/model.py` | Load model + tokenizer (eager attention, fp16 on GPU) |
| `src/hds/hooks.py` | `ResidualCapture`: forward hooks that copy the residual stream from chosen layers |
| `src/hds/lens.py` | Logit lens: decode intermediate layers into tokens |
| `src/hds/features.py` | The three feature families, per sentence |
| `src/hds/data/truth.py` | Warm-up true/false city statements (Geometry of Truth) |
| `src/hds/data/ragtruth.py` | RAGTruth loading, span checking, sentence labels, char→token alignment |
| `src/hds/probes.py` | Probes, grouped splits, layer sweep, controls, threshold choice |
| `src/hds/guard.py` | The runtime guardrail |

**Layer convention:** "layer L" = `hidden_states[L]` from Hugging Face. 0 is the embeddings and
L is the output of block L; the last index also includes the final norm.

## Experiments, in order

| Script | Question | Hardware | Time (T4) |
|---|---|---|---|
| `exp01_logit_lens.py` | At which layer does the answer appear? | GPU or CPU (0.5B) | ~2 min |
| `exp02_truth_probe.py` | Can a linear probe read "true vs false" from hidden states? Which layer? | GPU or CPU (0.5B) | ~5 min |
| `exp03_ragtruth_features.py` | Extract features A, B, C for RAGTruth sentences | GPU | ~20–40 min for 550 responses |
| `exp04_ragtruth_probes.py` | Which signal detects unfaithful sentences best? Do they combine? Transfer across tasks? | CPU | seconds |
| `exp05_guardrail_demo.py` | Whole loop on your own document + question | GPU or CPU | ~1 min |

Each script's docstring says what to look for in its output.

### On Kaggle (recommended)
Open `notebooks/kaggle_quickstart.ipynb` in Kaggle with **GPU T4** and **Internet on**, then run the cells top to bottom.

### Locally / CPU smoke test
```powershell
python -m venv .venv
.venv\Scripts\python -m pip install torch --index-url https://download.pytorch.org/whl/cpu
.venv\Scripts\python -m pip install -r requirements.txt
.venv\Scripts\python -m pytest                       # tiny random model, no downloads
.venv\Scripts\python experiments\exp01_logit_lens.py --model Qwen/Qwen2.5-0.5B-Instruct
```
For CPU runs of exp03–05 pass `--model Qwen/Qwen2.5-0.5B-Instruct` to exp03, then `--tag Qwen2.5-0.5B-Instruct`
to exp04 and exp05, with small `--train/--test` numbers.

## Things to check before trusting a number
- **Alignment:** run `exp03 --inspect` and confirm the tokens printed under each sentence are that sentence.
- **Leakage:** RAGTruth has ~6 responses per source document; validation splits are grouped by `source_id`.
- **Controls:** a probe must beat the *length-only* and *task-only* baselines printed by exp04.
- **Distribution shift:** probes learn from RAGTruth responses written by other models; exp05 scores Qwen's own answers.

## Data
Downloaded automatically into `data/` (git-ignored):
[RAGTruth](https://github.com/ParticleMedia/RAGTruth) (Niu et al., ACL 2024) and
[Geometry of Truth](https://github.com/saprmarks/geometry-of-truth) `cities.csv` (Marks & Tegmark, 2023).
