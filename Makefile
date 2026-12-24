.PHONY: dev backend frontend test typecheck lint clean

dev:
	@bash scripts/dev.sh

backend:
	venv/bin/uvicorn backend.main:app --host 127.0.0.1 --port 8000 --reload

frontend:
	cd frontend && npm run dev

test:
	venv/bin/pytest -q --no-cov tests/

typecheck:
	cd frontend && npm run type-check

check: test typecheck

clean:
	rm -f next.log .coverage
	rm -rf htmlcov .pytest_cache
