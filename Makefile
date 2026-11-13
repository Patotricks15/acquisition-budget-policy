.PHONY: install test notebook reproduce

install:
	pip install -e ".[dev]"

test:
	pytest

notebook:
	jupytext --to ipynb notebooks/lt06_acquisition_budget.py
	jupyter nbconvert --to notebook --execute --inplace notebooks/lt06_acquisition_budget.ipynb --ExecutePreprocessor.timeout=1800

reproduce: test notebook
