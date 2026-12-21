.PHONY: install lint test fusion baseline vr-serve open3d clean

install:
	pip install -r requirements.txt --break-system-packages

lint:
	ruff check src/biosensor_lipid src/fusion src/ecg scripts tests

test:
	pytest tests/ -v

baseline:
	python scripts/train_validated_baseline.py

fusion:
	python scripts/run_fusion.py

vr-serve:
	cd src/vr && python -m http.server 8000

open3d:
	python vr_prototype/open3d_heart_viewer.py 75

clean:
	find . -type d -name "__pycache__" -not -path "./.git/*" -exec rm -rf {} + 2>/dev/null; true
