.PHONY: install test lint demo serve

install:
	pip install -e ".[embed,pdf,dev]"

test:
	pytest -q

lint:
	ruff check evidence_grounded_doc_rag tests

demo:
	lumen ingest data/docs
	lumen ask "How many approvals does a billing change need?"
	lumen eval data/eval.jsonl --k 3

serve:
	lumen serve
