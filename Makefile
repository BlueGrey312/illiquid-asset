.PHONY: run test benchmark docker-run

run:
	python -m src.cli run

test:
	python -m pytest -v

benchmark:
	python -m src.cli benchmark

docker-run:
	docker build -t yubi-illiquid-valuation . && docker run --rm yubi-illiquid-valuation
