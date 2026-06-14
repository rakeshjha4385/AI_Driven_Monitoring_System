# =============================================================================
#  AI-Driven Monitoring System — Demo Makefile
#  MTech AI/ML Dissertation — Semester 4
# =============================================================================
#  Quick-start commands
#  --------------------
#  make demo          → start MLflow server + Streamlit dashboard (full demo)
#  make pipeline      → run the monitoring pipeline once
#  make mlflow        → start only the MLflow tracking server
#  make dashboard     → start only the Streamlit dashboard
#  make stop          → stop all background servers
#  make clean-runs    → wipe MLflow run history (fresh demo state)
# =============================================================================

VENV        = .venv/bin
PYTHON      = $(VENV)/python
STREAMLIT   = $(VENV)/streamlit
MLFLOW      = $(VENV)/mlflow
PYTHONPATH  = PYTHONPATH=.
ENV         ?= dev

.PHONY: demo pipeline mlflow dashboard stop clean-runs help

# ---------------------------------------------------------------------------
# Full demo: start MLflow server, run pipeline, then open dashboard
# ---------------------------------------------------------------------------
demo: mlflow-start pipeline dashboard

# ---------------------------------------------------------------------------
# Run the monitoring pipeline
# ---------------------------------------------------------------------------
pipeline:
	@echo ""
	@echo "======================================================"
	@echo "  Running AI Monitoring Pipeline  (ENV=$(ENV))"
	@echo "======================================================"
	$(PYTHONPATH) $(PYTHON) src/main.py

# ---------------------------------------------------------------------------
# Start MLflow tracking server (background)
# ---------------------------------------------------------------------------
mlflow-start:
	@echo "Starting MLflow tracking server on http://localhost:5000 ..."
	@pkill -f "mlflow server" 2>/dev/null || true
	@sleep 1
	$(MLFLOW) server \
		--host 127.0.0.1 \
		--port 5000 \
		--backend-store-uri sqlite:///mlflow.db \
		--default-artifact-root ./mlruns \
		&>/tmp/mlflow_server.log &
	@sleep 3
	@echo "MLflow UI: http://localhost:5000"

# Alias
mlflow: mlflow-start

# ---------------------------------------------------------------------------
# Start Streamlit dashboard (foreground — keeps terminal live for demo)
# ---------------------------------------------------------------------------
dashboard:
	@echo ""
	@echo "======================================================"
	@echo "  Starting Streamlit Dashboard"
	@echo "  Open: http://localhost:8501"
	@echo "======================================================"
	$(PYTHONPATH) $(STREAMLIT) run src/dashboard/app.py \
		--server.port 8501 \
		--server.headless false \
		--browser.gatherUsageStats false

# ---------------------------------------------------------------------------
# Stop all background servers
# ---------------------------------------------------------------------------
stop:
	@echo "Stopping MLflow server and Streamlit ..."
	@pkill -f "mlflow server" 2>/dev/null || true
	@pkill -f "streamlit run" 2>/dev/null || true
	@echo "Done."

# ---------------------------------------------------------------------------
# Wipe MLflow run history for a clean demo slate
# ---------------------------------------------------------------------------
clean-runs:
	@echo "Removing MLflow run history ..."
	rm -rf mlruns mlflow.db
	@echo "Clean state ready."

# ---------------------------------------------------------------------------
# Help
# ---------------------------------------------------------------------------
help:
	@echo ""
	@echo "AI-Driven Monitoring System — Demo Commands"
	@echo "--------------------------------------------"
	@echo "  make demo         Full demo (MLflow + pipeline + dashboard)"
	@echo "  make pipeline     Run monitoring pipeline once"
	@echo "  make mlflow       Start MLflow server only"
	@echo "  make dashboard    Start Streamlit dashboard only"
	@echo "  make stop         Stop all background servers"
	@echo "  make clean-runs   Wipe MLflow history (fresh demo)"
	@echo ""
	@echo "Cloud provider switching (no code changes needed):"
	@echo "  ENV=dev  make pipeline   → local filesystem"
	@echo "  ENV=qa   make pipeline   → AWS S3 + SNS"
	@echo "  ENV=prod make pipeline   → GCP GCS + Pub/Sub"
	@echo ""
