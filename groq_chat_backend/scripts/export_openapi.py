import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from app.main import app

schema = app.openapi()
Path("openapi.json").write_text(json.dumps(schema, indent=2), encoding="utf-8")
try:
    import yaml

    Path("openapi.yaml").write_text(
        yaml.safe_dump(schema, sort_keys=False, allow_unicode=True), encoding="utf-8"
    )
except ImportError:
    print("PyYAML not installed; wrote openapi.json only.")
print(f"Exported OpenAPI {schema['openapi']} with {len(schema['paths'])} paths")
