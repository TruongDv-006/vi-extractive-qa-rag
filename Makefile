PYTHON ?= python -X utf8
CONFIG ?= configs/retrieval/bm25_syllable.yaml
RAG_CONFIG ?= configs/rag/rag_bm25.yaml

.PHONY: setup lint test data quyche index eval-retrieval retrieval-week2 rag tables demo
setup:
	$(PYTHON) -m pip install -r requirements.txt
	$(PYTHON) -m pip install -e .
lint:
	$(PYTHON) -m ruff check src scripts app tests
test:
	$(PYTHON) -m pytest -q
data:
	$(PYTHON) scripts/data/prepare_viquad.py
	$(PYTHON) scripts/data/build_corpus.py --config configs/base.yaml
quyche:
	$(PYTHON) scripts/data/prepare_quyche.py --config configs/base.yaml
index:
	$(PYTHON) scripts/retrieval/build_index.py --config $(CONFIG)
eval-retrieval:
	$(PYTHON) scripts/retrieval/eval_retrieval.py --config $(CONFIG) --split val
	$(PYTHON) scripts/retrieval/eval_retrieval.py --config $(CONFIG) --split test
retrieval-week2:
	$(PYTHON) scripts/retrieval/run_week2.py
rag:
	$(PYTHON) scripts/rag/run_rag.py --config $(RAG_CONFIG)
tables:
	$(PYTHON) scripts/report/make_tables.py
demo:
	$(PYTHON) app/app.py --config configs/demo/demo.yaml

.PHONY: retrieval-week3 quyche-week3-bm25 quyche-chunking
retrieval-week3:
	$(PYTHON) scripts/retrieval/run_week3.py
quyche-week3-bm25:
	$(PYTHON) scripts/retrieval/eval_quyche.py --systems bm25
quyche-chunking:
	$(PYTHON) scripts/retrieval/eval_quyche.py --chunking

.PHONY: figures report
figures:
	$(PYTHON) scripts/report/make_figures.py
report: tables figures
