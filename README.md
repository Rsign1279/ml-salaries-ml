# Salary Predictor

Linear regression salary predictor with a Streamlit app.

## Setup

Requires Python 3.10 or newer.

```bash
git clone https://github.com/Rsign1279/ml-salaries-ml.git
cd ml-salaries-ml
python3 -m venv .venv
source .venv/bin/activate   # Windows: .venv\Scripts\activate
pip install -r requirements.txt
```

## Run

```bash
jupyter notebook Linear_Reg_SkLearn_v2.ipynb
streamlit run SalaryApp.py
```

## Notes

- `Salaries.h5` is a Python pickle. Only load pickle files you trust.

The saved model was created with scikit-learn 1.7.2, so use that version to load it.

## Files

- `Linear_Reg_SkLearn_v2.ipynb`
- `Salaries.h5`
- `SalaryApp.py`
