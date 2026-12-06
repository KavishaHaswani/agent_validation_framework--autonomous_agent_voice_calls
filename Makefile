PYTHON ?= python
DB ?= auditor.db
ARGS ?=
export PYTHONPATH := src

.PHONY: run seed audit reaudit replay-dlq reconcile purge loadtest eval ui test

run:
	$(PYTHON) -m auditor.cli run --db $(DB) $(ARGS)

seed:
	$(PYTHON) -m auditor.cli seed --db $(DB) $(ARGS)

audit:
	$(PYTHON) -m auditor.cli audit --db $(DB) $(ARGS)

reaudit:
	$(PYTHON) -m auditor.cli reaudit --db $(DB) $(ARGS)

replay-dlq:
	$(PYTHON) -m auditor.cli replay-dlq --db $(DB) $(ARGS)

reconcile:
	$(PYTHON) -m auditor.cli reconcile --db $(DB) $(ARGS)

purge:
	$(PYTHON) -m auditor.cli purge --db $(DB) $(ARGS)

loadtest:
	$(PYTHON) -m auditor.cli loadtest $(ARGS)

eval:
	$(PYTHON) -m auditor.cli eval $(ARGS)

ui:
	$(PYTHON) -m auditor.cli ui $(ARGS)

test:
	$(PYTHON) -m pytest
