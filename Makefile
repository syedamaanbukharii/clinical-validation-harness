.PHONY: help env install demo test lint format clean

help:
	@grep -E '^[a-z-]+:.*?## .*$$' $(MAKEFILE_LIST) | awk 'BEGIN{FS=":.*?## "};{printf "  \033[36m%-10s\033[0m %s\n",$$1,$$2}'

env:  ## create .env from the template (git-ignored)
	@test -f .env || (cp .env.example .env && echo "created .env -- it is git-ignored")

install:  ## install with dev extras
	python3 -m pip install -e ".[dev]"

demo:  ## run the planted-defect scenarios
	python3 -m clinval.cli demo

test:  ## run the test suite
	python3 -m pytest --cov=clinval --cov-report=term-missing

lint:  ## static checks
	ruff check src tests examples && ruff format --check src tests examples

format:  ## auto-format
	ruff format src tests examples && ruff check --fix src tests examples

clean:
	rm -rf .pytest_cache .ruff_cache .coverage htmlcov
	find . -type d -name __pycache__ -prune -exec rm -rf {} +
