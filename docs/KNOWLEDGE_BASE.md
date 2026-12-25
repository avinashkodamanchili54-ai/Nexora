# Knowledge base

Everything the assistant can look up is in one file, `backend/local_data/knowledge.db`: the passages, the keyword index
and the vector index (`sqlite-vec`). Embedding model: `intfloat/multilingual-e5-small`.

| Collection | What | Used for |
|---|---|---|
| `register` | CIB&RC pesticide registers | The only source of pesticide doses |
| `state_guide` | ICAR, ANGRAU, APCNF, CRIDA, PAU, TNAU and AAU guides, each passage with its state | Varieties, sowing, fertiliser, animals |
| `guide` | NCONF natural farming modules and organic practices | Natural farming, soil |
| `kcc` | Kisan Call Centre answers, amounts removed when a pesticide may be meant | Everyday questions |
| `report` | ICAR annual report 2007-08 | Background |

## Add, change or remove a file

1. Put the PDF in `ragsource/state_guides/`. It must hold real text, not scanned pictures.
2. Add it to `ragsource/sources.json`:

   ```json
   [
     {
       "file": "state_guides/Odisha_Kharif_2026.pdf",
       "title": "OUAT Package of Practices, Odisha: Kharif (2026)",
       "state": "Odisha",
       "first_page": 9
     }
   ]
   ```

   `first_page` skips the cover and contents. `last_page` is optional. For a national document use `"kind": "manual"` and leave out `state`.
3. Update the database:

   ```bash
   cd backend && nice ../.venv/bin/python -m scripts.build_knowledge_base --workers 1 --second-reader local_data/second_reader.json
   ```

Only new and changed passages are embedded, in small batches. A running app sees the update without a restart. If the
update fails, the database stays as it was. To replace a file, keep its name; to remove one, delete it and its entry.
A new pesticide register must also be read again with `scripts.read_with_docling` (on Kaggle, it needs a lot of memory).

Always keep `--second-reader`: without it, doses that only one PDF reader found would count as checked.

## How the state is chosen

`app/services/india_places.py` finds the state from the farm's place name or map position. A state named in the question
comes first. State guides of other states are used only when the farmer's own state has nothing, one passage, clearly marked.
Which state a call-centre answer came from is found by `scripts/kcc_states.py`.
