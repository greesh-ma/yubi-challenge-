.PHONY: run test bench lint

run:
	docker build -t yubi-bond . && docker run --rm yubi-bond

test:
	docker build -t yubi-bond . && docker run --rm yubi-bond pytest -v

bench:
	docker build -t yubi-bond . && docker run --rm yubi-bond python -m src.cli bench

lint:
	docker build -t yubi-bond . && docker run --rm yubi-bond sh -c "ruff check src tests && ruff format --check src tests"
