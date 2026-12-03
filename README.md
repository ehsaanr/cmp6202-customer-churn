# CMP6202 Customer Churn Prediction

Reproducibility files for the report **Predicting Customer Churn in the Telecommunications Industry Using Machine Learning**.

## Files

- `notebooks/Customer_Churn.ipynb` — annotated Colab notebook with saved analysis outputs.
- `src/customer_churn.py` — runnable Python script that reproduces the analysis and figures.
- `Customer Churn.csv` — the raw dataset used in the analysis.
- `requirements.txt` — Python packages required by the script.

## Run the script

Use Python 3.10 or later from this folder:

```bash
python -m pip install -r requirements.txt
python src/customer_churn.py
```

The script writes tables to `outputs/` and charts to `outputs/figures/`.

## Run the notebook

Open `notebooks/Customer_Churn.ipynb` in Google Colab and run all cells in order. Its first code cell downloads the dataset from UCI. The final cells display the results and prepare the report-chart ZIP.

## Dataset source

Iranian Churn [Dataset]. (2020). UCI Machine Learning Repository. https://doi.org/10.24432/C5JW3Z. Licensed under CC BY 4.0.
