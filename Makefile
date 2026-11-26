PYTHON ?= python
CONFIG ?= configs/retrieval/bm25_syllable.yaml
RAG_CONFIG ?= configs/rag/rag_bm25.yaml

.PHONY: setup lint test data quyche index eval-retrieval retrieval-week2 rag tables demo
setup:
	$(PYTHON) -m pip install -r requirements.txt
	$(PYTHON) -m pip install -e .
lint:
	$(PYTHON) -m ruff check src/viqa/common src/viqa/text src/viqa/data src/viqa/retrieval scripts/data scripts/retrieval scripts/report tests/test_quyche_qa.py tests/test_retrieval_week2.py tests/test_retrieval_memory.py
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
