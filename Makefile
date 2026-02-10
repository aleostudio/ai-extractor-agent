.PHONY: help setup dev test clean

help: ## Show help
	@grep -E '^[a-zA-Z_-]+:.*?## .*$$' $(MAKEFILE_LIST) | sort | \
		awk 'BEGIN {FS = ":.*?## "}; {printf "\033[36m%-20s\033[0m %s\n", $$1, $$2}'

setup: ## Install deps + download spaCy model
	uv sync
	uv pip install https://github.com/explosion/spacy-models/releases/download/it_core_news_lg-3.8.0/it_core_news_lg-3.8.0-py3-none-any.whl
	@echo ""
	@echo "Setup complete! Run 'make dev' to start"

dev: ## Start API server
	uv run uvicorn app.main:app --host 0.0.0.0 --port 9501 --reload

test: ## Run tests
	uv run pytest tests/ -v

clean: ## Clean caches
	find . -type d -name __pycache__ -exec rm -rf {} + 2>/dev/null || true