Backend (FastAPI)

Local run:
  python -m venv .venv
  .\.venv\Scripts\activate   (Windows)
  pip install -r requirements.txt
  uvicorn app.main:app --reload

Endpoints:
  GET  /health
  GET  /model-info
  POST /predict

NOTE: Train/export models first using notebooks/Train_Models_Colab_Style.ipynb.
This produces backend/models/*.joblib and backend/models/feature_names.json.
