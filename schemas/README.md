# Schemas

JSON Schema (draft 2020-12) definitions for this project's structured
outputs, plus real example files.

| Schema | Describes | Real examples |
|---|---|---|
| [`base_score.schema.json`](base_score.schema.json) | Echo/ECG "Base" model per-patient output (`data/base_scores/*.json`) | `data/base_scores/` |
| [`unified_score.schema.json`](unified_score.schema.json) | Fusion module's official per-patient output (Task 4.6) | [`examples/`](examples/), `results/fusion/unified_scores/` |

Validate a file against a schema:

```bash
pip install jsonschema
python -c "
import json, jsonschema
schema = json.load(open('schemas/unified_score.schema.json'))
data = json.load(open('schemas/examples/PAT_00003.json'))
jsonschema.validate(data, schema)
print('valid')
"
```
