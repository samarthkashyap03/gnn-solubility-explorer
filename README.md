# 🧪 Delaney Molecular Solubility Explorer

An interactive Streamlit dashboard for exploring and analyzing aqueous solubility (ESOL) across 1,128 drug-like chemical compounds from the Delaney dataset.

---

## 🌟 Features

- **Overview Metrics**: Total compounds filtered, average molecular weight, average measured solubility, and model correlation ($R^2$).
- **Model Fit Analysis**: Interactive scatter plot of Measured vs. ESOL Predicted Solubility with an ideal parity reference line.
- **Structure-Property Relationships**: Scatter plot showing the impact of Molecular Weight and Ring Count on aqueous solubility.
- **Interactive Filtering**: Filter by molecular weight range, number of rings, and search by compound name.
- **Data Explorer**: Expandable raw dataset table with chemical names, SMILES strings, and physical descriptors.

---

## 🚀 Quick Start

### 1. Clone & Set Up Virtual Environment

```bash
# Create virtual environment
python -m venv .venv

# Activate virtual environment
# Windows (PowerShell):
.\.venv\Scripts\Activate.ps1
# macOS/Linux:
source .venv/bin/activate
```

### 2. Install Dependencies

```bash
pip install -r requirements.txt
```

### 3. Run the Dashboard

```bash
streamlit run app.py
```

Open your browser at `http://localhost:8501`.

---

## 📁 Project Structure

```
streamlit-tutorial/
├── app.py                   # Streamlit dashboard application
├── delaney-processed.csv    # Delaney aqueous solubility dataset
├── requirements.txt         # Python package dependencies
├── .gitignore               # Ignored files (virtual environments, caches, etc.)
└── README.md                # Project documentation
```
