# Edge AI Drone Security System

This project is a final-year undergraduate dissertation project focused on anomaly detection for UAV environments using a lightweight edge AI pipeline.

## Features

- Synthetic drone telemetry dataset generation
- Machine learning model training and evaluation
- Real-time anomaly monitoring
- Dashboard visualisation using Streamlit
- Mission Planner / ArduPilot SITL used for contextual UAV simulation

## Project Structure

- `src/generate_dataset.py` - dataset generation
- `src/train_model.py` - model training
- `src/evaluate_model.py` - evaluation and confusion matrix
- `src/run_edge_monitor.py` - live anomaly detection
- `dashboard.py` - Streamlit dashboard

## Setup

Create and activate a virtual environment, then install dependencies:

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
pip install -r requirements.txt

## Reproducibility

To reproduce results:

1. Generate dataset:
   python src/generate_dataset.py

2. Train model:
   python src/train_model.py

3. Evaluate:
   python src/evaluate_model.py

4. Run monitoring system:
   python src/run_edge_monitor.py

5. Launch dashboard:
   streamlit run dashboard.py