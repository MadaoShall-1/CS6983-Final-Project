# Seattle Permit Planner: the Streamlit app, plus everything the scripts in src/ need to reproduce
# the results (frozen raw snapshot, processed data, deployed model, reports).
#
# Build and run (from the project folder):
#     docker build -t permit-planner .
#     docker run --rm -p 8501:8501 permit-planner          # app at http://localhost:8501
# or: docker compose up --build
#
# Check the app without a browser (core case vs models/model_info.json):
#     docker run --rm permit-planner python app/check_app.py
# Any other script works the same way, e.g. python src/check_dataset.py. Files a script writes stay
# inside that container; the image itself keeps the committed versions.

# Python 3.12.7: the version the pinned packages and models/permit_planner.joblib were made with.
FROM python:3.12.7-slim-bookworm

# Seattle time, so the form's default acceptance date ("today") is the Seattle date, not UTC's.
ENV TZ=America/Los_Angeles \
    PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PIP_NO_CACHE_DIR=1 \
    PIP_DISABLE_PIP_VERSION_CHECK=1 \
    PIP_ROOT_USER_ACTION=ignore

WORKDIR /app

# Packages first, so a code or data change does not reinstall them.
COPY requirements.txt .
RUN pip install -r requirements.txt

# Run as a normal user. It owns /app so the scripts in src/ can write their outputs.
RUN useradd --create-home --uid 1000 planner
COPY --chown=planner:planner . .
USER planner

EXPOSE 8501

# Streamlit's own health endpoint (the image has no curl, so use Python).
HEALTHCHECK --interval=30s --timeout=5s --start-period=60s --retries=3 \
    CMD python -c "import urllib.request; urllib.request.urlopen('http://localhost:8501/_stcore/health', timeout=4)"

# .streamlit/config.toml binds to localhost for local runs; in a container the app has to listen
# on all interfaces so the published port reaches it. browser.serverAddress=localhost (Streamlit's
# default value) makes the log show http://localhost:8501 instead of looking up and printing the
# machine's public IP. No file watching: the code in the image does not change.
CMD ["streamlit", "run", "app/streamlit_app.py", "--server.address=0.0.0.0", "--server.port=8501", \
     "--server.headless=true", "--browser.serverAddress=localhost", "--server.fileWatcherType=none"]
