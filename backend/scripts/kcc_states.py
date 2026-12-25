"""Find which state each stored call-centre answer came from.

    cd backend && ../.venv/bin/python -m scripts.kcc_states

kcc_rag.db was saved without the state. This reads the same calls from data.gov.in again, state by state, and saves
only `hash -> states` in local_data/kcc_states.json. No question, answer or name from the calls is saved.
Finished states are kept, so it can be stopped and started again.
"""

import json
import os
import sqlite3
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

from scripts import kcc_etl_and_rag as etl

DATA_DIR = Path(__file__).resolve().parents[1] / "local_data"
OUT = DATA_DIR / "kcc_states.json"


def main() -> None:
    key = os.environ.get("DATA_GOV_API_KEY") or etl.DEFAULT_API_KEY
    with sqlite3.connect(f"file:{DATA_DIR / 'kcc_rag.db'}?mode=ro", uri=True) as conn:
        wanted = {etl.qa_hash(q, a) for q, a in conn.execute("SELECT query, answer FROM kcc_qa")}
    saved = json.loads(OUT.read_text()) if OUT.exists() else {"done": [], "states": {}}
    for state in etl.INDIAN_STATES:
        if state in saved["done"]:
            continue
        with ThreadPoolExecutor(4) as pool:
            pages = list(pool.map(lambda year: etl.fetch_kcc_csv_page(key, state, year, 0, retries=2), etl.DEFAULT_YEARS))
        rows = [row for page in pages for row in page]
        for row in rows:
            pair = etl.clean_kcc_row(row)
            if pair and (h := etl.qa_hash(*pair)) in wanted and state not in saved["states"].setdefault(h, []):
                saved["states"][h].append(state)
        if rows:  # a state with no rows at all may be a network failure, so it is tried again next time
            saved["done"].append(state)
        OUT.write_text(json.dumps(saved))
        print(f"{state}: {len(rows)} calls read; {len(saved['states'])} of {len(wanted)} answers have a state", flush=True)


if __name__ == "__main__":
    main()
