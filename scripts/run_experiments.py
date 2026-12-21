from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'src'))

from credit_fairness.experiments import run

if __name__ == '__main__':
    import argparse

    parser = argparse.ArgumentParser()
    parser.add_argument('--smoke', action='store_true')
    smoke = parser.parse_args().smoke
    run(smoke)
    if not smoke:
        from finalize import main

        main(regenerate=False, attach_mlflow=True, require_mlflow=True)
