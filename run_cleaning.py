
from pathlib import Path
from src.data_cleaning import clean_full_dataset

BASE = Path(__file__).resolve().parent

SAMPLE = BASE / "data" / "sample"
PROCESSED = BASE / "data" / "processed"

PROCESSED.mkdir(parents=True, exist_ok=True)

DATASETS = [
    {
        "name": "Clicks",
        "source": SAMPLE / "clicks-sample.dat",
        "output": PROCESSED / "clicks-sample-cleaned.csv",
        "type": "clicks",
        "ids": ["session_id", "item_id"],
    },
    {
        "name": "Buys",
        "source": SAMPLE / "buys-sample.dat",
        "output": PROCESSED / "buys-sample-cleaned.csv",
        "type": "buys",
        "ids": ["session_id", "item_id"],
    },
]

for dataset in DATASETS:
    print("\n" + "=" * 55)
    print(f"Cleaning {dataset['name']}...")
    print("=" * 55)

    if not dataset["source"].is_file():
        raise FileNotFoundError(
            f"Source file not found: {dataset['source']}"
        )

    result = clean_full_dataset(
        source_path=dataset["source"],
        dataset_type=dataset["type"],
        output_path=dataset["output"],
        chunksize=100_000,
        remove_duplicates=True,
        missing_rules={},
        cleaning_options={
            "id_columns": dataset["ids"],
            "drop_columns": [],
        },
    )

    print(f"Rows before       : {result['input_rows']:,}")
    print(f"Rows after        : {result['output_rows']:,}")
    print(f"Rows removed      : {result['input_rows'] - result['output_rows']:,}")
    print(f"Duplicates removed: {result['duplicates_removed']:,}")
    print(f"Output file       : {result['output_path']}")

print("\nAll cleaning operations completed!")
