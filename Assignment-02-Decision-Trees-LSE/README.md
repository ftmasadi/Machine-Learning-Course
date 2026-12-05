# Decision Trees and Least Squares – Part B4 code

Machine Learning course, Shahid Bahonar University of Kerman.

## Files
- `src/regression.py` – design matrix, normal equation (`np.linalg.solve`), standardization and
  conversion of theta back to original units, batch GD, incremental GD, stopping conditions (i)-(iii).
- `run_all.py` – reproduces every B4 number, table (CSV) and figure from the recorded seeds 0-19.

## Run
```
pip install -r requirements.txt
python run_all.py
```
Outputs are written to `results/`. Python version used: <write your version here>

## Open in Google Colab
```
For convenience, click on the "Open_in_Colab.ipynb" file in the repository to open the notebook in Google Colab. You can then run the code cells and view the generated outputs, tables, and figures directly in Colab, without setting up a local Python environment.
```
## Notes
- No ready-made ML tools for the reported results (`np.linalg.lstsq` appears only as a cross-check assert).
- Std = sample standard deviation (ddof = 1) for feature scaling and for run statistics; median/IQR use NumPy linear percentiles.
- Runs ended by condition (ii) or (iii) are counted separately and excluded from the epoch statistics.
