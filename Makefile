PYTHON ?= python
DB ?= auditor.db
ARGS ?=
export PYTHONPATH := src

.PHONY: run seed audit reaudit replay-dlq reconcile purge loadtest eval ui test synth-1k synth-100k synth-load audio-adapter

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

synth-1k:
	$(PYTHON) -m synth.inject --n 1000 --out tests/load/calls-1k.jsonl $(ARGS)

synth-100k:
	$(PYTHON) -m synth.inject --n 100000 --out tests/load/calls-100k.jsonl $(ARGS)

synth-load: synth-1k synth-100k

audio-adapter:
	$(PYTHON) -m synth.audio_adapter --input $(ARGS)

eval:
	$(PYTHON) -m auditor.cli eval $(ARGS)

ui:
	$(PYTHON) -m auditor.cli ui $(ARGS)

test:
	$(PYTHON) -m pytest
