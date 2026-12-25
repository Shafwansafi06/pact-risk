"""Export the labelled-examples requests (same text Claude received in E109/E110/E114) for another model family.

    python scripts/export_example_requests.py OUT.jsonl      (PYTHONPATH=src)
One line per training item: {"example_id", "system", "user", "schema"}. Send system + user, ask for JSON matching schema,
one validated answer per item. Examples never come from the item's own scenario group.
The file contains dataset text and training labels: keep it private, do not commit it.
"""
import json
import sys

from pact import ensemble_e114 as E

train, jobs, _ = E.setup()
with open(sys.argv[1], "w", encoding="utf-8") as f:
    for e in train:
        _, system, user, schema, _ = jobs[e.example_id][0]
        f.write(json.dumps({"example_id": e.example_id, "system": system, "user": user, "schema": schema}, ensure_ascii=False) + "\n")
print("wrote", len(train), "requests to", sys.argv[1])
