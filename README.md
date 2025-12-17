# Intelligent Intrusion Detection System (IDS)

This project aims to develop an intelligent IDS using Machine Learning and Deep Learning techniques to detect network anomalies and attacks.

## Project Structure
- `data/`: Contains raw and processed datasets.
- `notebooks/`: Jupyter notebooks for analysis and experimentation.
- `src/`: Source code for data processing, modeling, and visualization.
- `models/`: Trained models.
- `reports/`: Generated analysis reports.

## Setup
1. Install dependencies:
   ```bash
   pip install -r requirements.txt
   ```
2. Download the dataset:
   ```bash
   python src/data/download_dataset.py
   ```
3. Run the exploration notebook:
   ```bash
   jupyter notebook notebooks/01_initial_exploration.ipynb
   ```

## Usage
1. **Download Data**: `python src/data/download_dataset.py`
2. **Train Models** (Optional, models are saved): 
   - `python src/models/train_model.py` (Random Forest)
   - `python src/models/train_xgb.py` (XGBoost)
   - `python src/models/train_dl.py` (Deep Learning)
3. **Run Dashboard**:
   ```bash
   streamlit run src/app/app.py
   ```

## Reports
- **Comparison**: `reports/model_comparison.md`
- **Technical Report**: `reports/technical_report.md`
