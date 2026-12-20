.PHONY: demo test lint

demo:
	python main.py --mode synthetic

test:
	pytest -v

lint:
	ruff check .