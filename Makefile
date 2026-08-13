.PHONY: test rubric-eval lint run-all frontend

test:
	python3 -m unittest discover -s tests

rubric-eval:
	python3 -m linkedin_sandbox.cli rubric-eval

lint:
	python3 -m ruff check .

run-all:
	python3 -m linkedin_sandbox.cli run-all

frontend:
	python3 -m linkedin_sandbox.server --host 127.0.0.1 --port 8000
