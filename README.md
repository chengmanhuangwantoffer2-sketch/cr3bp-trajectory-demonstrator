# CR3BP Offline Runner + Display-only Website

This package separates heavy computation from the website:

1. `run_full_theory_to_csv.py` runs the Theory Team optimiser locally and exports CSV files.
2. `app_display_csv.py` is a Streamlit website that only reads those CSV files and displays the mission.

The website does **not** run the optimiser.

## Files

Place these files in the same project folder:

```text
final.py
run_full_theory_to_csv.py
app_display_csv.py
requirements.txt
```

## Install

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

## Step 1: quick test CSV generation

```bash
python run_full_theory_to_csv.py --profile fast --workers 1 --output-dir sample_outputs/full_theory --zip
```

## Step 2: open display website

```bash
streamlit run app_display_csv.py
```

In the sidebar choose:

```text
Result Source: Load local CSV folder
CSV results folder: sample_outputs/full_theory
```

## Step 3: full theory run

When the fast test works, run the full version locally:

```bash
python run_full_theory_to_csv.py --profile full --workers 4 --output-dir sample_outputs/full_theory --zip
```

If multiprocessing causes issues, use:

```bash
python run_full_theory_to_csv.py --profile full --workers 1 --output-dir sample_outputs/full_theory --zip
```

## Streamlit Cloud deployment

Deploy only the display website. Push these to GitHub:

```text
app_display_csv.py
requirements.txt
sample_outputs/full_theory/*.csv
```

In Streamlit Cloud set:

```text
Main file path: app_display_csv.py
```

Alternatively, do not push CSVs and upload `full_theory_results.zip` inside the website.
