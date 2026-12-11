# LAB 5: Evaluation of Information Retrieval Systems (MEDLINE)

Information Retrieval, M2 SII, USTHB.

Eleven retrieval models from Labs 1 to 4, plus a pointwise Learning to Rank
model, evaluated on MEDLINE (1,033 documents, 30 queries, 696 relevance
judgments), with a Streamlit dashboard.

## 1. Setup (Windows, VS Code)

Needs Python 3.10 or newer. In the VS Code terminal or the Anaconda Prompt:

```bat
conda activate ir_env
cd path\to\ir_lab5
pip install -r requirements.txt