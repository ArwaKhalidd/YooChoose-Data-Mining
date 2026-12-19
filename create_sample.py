"""Prepare complete YooChoose Clicks, Buys, and Test samples.

Run from the project root:
    py prepare_samples.py

Outputs (same names used by the project):
    data/sample/clicks-sample.dat
    data/sample/buys-sample.dat
    data/sample/test-sample.dat

The raw files are read-only. Clicks and Test are selected independently.
The selector carries the final session across chunk boundaries so it does
not cut a session merely because a pandas chunk ended.
"""
from pathlib import Path
import pandas as pd


BASE = Path(__file__).resolve().parent
RAW = BASE / "data" / "raw"
SAMPLE = BASE / "data" / "sample"

CLICKS_FILE = RAW / "yoochoose-clicks.dat"
BUYS_FILE = RAW / "yoochoose-buys.dat"
TEST_FILE = RAW / "yoochoose-test.dat"

SAMPLE.mkdir(parents=True, exist_ok=True)

TARGET_CLICKS = 500_000
TARGET_TEST_CLICKS = 100_000
CHUNK_SIZE = 100_000

CLICK_COLUMNS = ["session_id", "timestamp", "item_id", "category"]
BUY_COLUMNS = ["session_id", "timestamp", "item_id", "price", "quantity"]


def check_sources():
    for path in (CLICKS_FILE, BUYS_FILE, TEST_FILE):
        if not path.is_file():
            raise FileNotFoundError(f"Required raw file was not found: {path}")


def select_complete_sessions(file_path, columns, target_rows, label):
    """Select whole contiguous sessions in source order.

    YooChoose records are organized by session. The final session in each
    chunk is held until the next chunk is read, preventing boundary truncation.
    """
    selected_parts = []
    selected_session_ids = set()
    selected_rows = 0
    carry = None

    print(f"\nSelecting complete {label} sessions (target: {target_rows:,} rows)...")

    reader = pd.read_csv(
        file_path,
        header=None,
        names=columns,
        dtype="string",
        chunksize=CHUNK_SIZE,
    )

    for chunk in reader:
        if chunk.empty:
            continue

        if carry is not None and not carry.empty:
            chunk = pd.concat([carry, chunk], ignore_index=True)

        last_session_id = chunk.iloc[-1]["session_id"]

        # Hold the last session: it may continue in the next chunk.
        finalized = chunk.loc[chunk["session_id"] != last_session_id]
        carry = chunk.loc[chunk["session_id"] == last_session_id].copy()

        if finalized.empty:
            continue

        for session_id, group in finalized.groupby("session_id", sort=False):
            if session_id in selected_session_ids:
                raise ValueError(
                    f"{label}: session {session_id} appeared in a non-contiguous "
                    "location. The source ordering assumption is not satisfied."
                )

            selected_session_ids.add(session_id)
            selected_parts.append(group)
            selected_rows += len(group)

            if selected_rows >= target_rows:
                break

        if selected_rows >= target_rows:
            break

    else:
        # End of file: the held final session is now complete.
        if carry is not None and not carry.empty and selected_rows < target_rows:
            for session_id, group in carry.groupby("session_id", sort=False):
                if session_id in selected_session_ids:
                    raise ValueError(
                        f"{label}: session {session_id} appeared more than once."
                    )
                selected_session_ids.add(session_id)
                selected_parts.append(group)
                selected_rows += len(group)
                if selected_rows >= target_rows:
                    break

    if not selected_parts:
        raise ValueError(f"No {label} rows were selected. Check the source file.")

    selected = pd.concat(selected_parts, ignore_index=True)
    return selected, selected_session_ids


def save_sample(dataframe, output_path):
    output_path.parent.mkdir(parents=True, exist_ok=True)
    dataframe.to_csv(output_path, index=False, header=False)


def main():
    check_sources()

    # 1) Training clicks: select complete sessions from the clicks source.
    clicks_sample, train_session_ids = select_complete_sessions(
        CLICKS_FILE,
        CLICK_COLUMNS,
        TARGET_CLICKS,
        "training clicks",
    )

    clicks_output = SAMPLE / "clicks-sample.dat"
    save_sample(clicks_sample, clicks_output)

    print(f"Training sessions selected: {len(train_session_ids):,}")
    print(f"Training click rows       : {len(clicks_sample):,}")
    print(f"Saved                     : {clicks_output}")

    # 2) Buys: keep every purchase belonging to the selected training sessions.
    print("\nExtracting buys for the selected training sessions...")
    buy_parts = []

    for chunk in pd.read_csv(
        BUYS_FILE,
        header=None,
        names=BUY_COLUMNS,
        dtype="string",
        chunksize=CHUNK_SIZE,
    ):
        matched = chunk.loc[chunk["session_id"].isin(train_session_ids)]
        if not matched.empty:
            buy_parts.append(matched)

    if buy_parts:
        buys_sample = pd.concat(buy_parts, ignore_index=True)
    else:
        buys_sample = pd.DataFrame(columns=BUY_COLUMNS)

    buys_output = SAMPLE / "buys-sample.dat"
    save_sample(buys_sample, buys_output)

    print(f"Related buy rows           : {len(buys_sample):,}")
    print(f"Saved                      : {buys_output}")

    # 3) Test: select complete sessions independently from the official test file.
    test_sample, test_session_ids = select_complete_sessions(
        TEST_FILE,
        CLICK_COLUMNS,
        TARGET_TEST_CLICKS,
        "test",
    )

    test_output = SAMPLE / "test-sample.dat"
    save_sample(test_sample, test_output)

    overlap = train_session_ids.intersection(test_session_ids)

    print(f"\nTest sessions selected    : {len(test_session_ids):,}")
    print(f"Test click rows           : {len(test_sample):,}")
    print(f"Train/Test session overlap: {len(overlap):,}")
    print(f"Saved                     : {test_output}")

    if overlap:
        raise ValueError(
            "Some session IDs occur in both training and test samples. "
            "Review the source split before model training."
        )

    print("\nSample preparation completed.")
    print("Raw source files were not modified.")
    print("Note: YooChoose test has no corresponding purchase labels in this file.")


if __name__ == "__main__":
    main()
