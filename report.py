
from pathlib import Path
import csv

PROJECT_DIR = Path(__file__).resolve().parent
MLRUNS_DIR = PROJECT_DIR / "mlruns"

def read_values(folder):
    values = {}

    if not folder.exists():
        return values

    for file in folder.iterdir():
        if file.is_file():
            values[file.name] = file.read_text(
                encoding="utf-8"
            ).strip()

    return values


def read_metadata(file):
    result = {}

    if not file.exists():
        return result

    for line in file.read_text(encoding="utf-8").splitlines():
        if ":" in line:
            key, value = line.split(":", 1)
            result[key.strip()] = value.strip().strip("'\"")

    return result


def main():
    records = []

    for experiment_folder in MLRUNS_DIR.iterdir():
        if not experiment_folder.is_dir():
            continue

        if experiment_folder.name.startswith("."):
            continue

        for run_folder in experiment_folder.iterdir():
            if not run_folder.is_dir():
                continue

            meta = read_metadata(run_folder / "meta.yaml")

            if not meta:
                continue

            params = read_values(run_folder / "params")
            metrics = read_values(run_folder / "metrics")
            tags = read_values(run_folder / "tags")

            records.append({
                "run_name": tags.get("mlflow.runName", run_folder.name),
                "status": meta.get("status", "Unknown"),
                "parameters": params,
                "metrics": metrics
            })

    if not records:
        print("No experiment runs found.")
        return

    metric_names = sorted({
        name
        for record in records
        for name in record["metrics"]
    })

    param_names = sorted({
        name
        for record in records
        for name in record["parameters"]
    })

    output_file = PROJECT_DIR / "experiment_comparison.csv"

    columns = (
        ["run_name", "status"]
        + ["param_" + name for name in param_names]
        + ["metric_" + name for name in metric_names]
    )

    with output_file.open("w", newline="", encoding="utf-8") as file:
        writer = csv.DictWriter(file, fieldnames=columns)
        writer.writeheader()

        for record in records:
            row = {
                "run_name": record["run_name"],
                "status": record["status"]
            }

            for name, value in record["parameters"].items():
                row["param_" + name] = value

            for name, value in record["metrics"].items():
                row["metric_" + name] = value.split()[0]

            writer.writerow(row)

    print("\nEXPERIMENT COMPARISON REPORT")
    print("=" * 50)

    for record in records:
        print("\nExperiment:", record["run_name"])
        print("Status:", record["status"])
        print("Parameters:", record["parameters"])
        print("Metrics:", record["metrics"])

    print("\nReport saved successfully!")
    print("File:", output_file)


if __name__ == "__main__":
    main()

