"""
Validates schemas/examples/*.json against schemas/unified_score.schema.json.
These examples are real, un-truncated fusion outputs -- if this test fails,
either the schema or the export code has drifted from what's actually
produced.

Run: pytest tests/test_schemas.py -v
"""

import json
from pathlib import Path

import pytest

jsonschema = pytest.importorskip("jsonschema")

ROOT = Path(__file__).resolve().parents[1]
SCHEMA_PATH = ROOT / "schemas" / "unified_score.schema.json"
EXAMPLES_DIR = ROOT / "schemas" / "examples"


@pytest.fixture(scope="module")
def schema():
    return json.loads(SCHEMA_PATH.read_text())


@pytest.mark.parametrize(
    "example_path", sorted(EXAMPLES_DIR.glob("*.json")), ids=lambda p: p.name
)
def test_example_validates_against_unified_score_schema(example_path, schema):
    data = json.loads(example_path.read_text())
    jsonschema.validate(data, schema)
