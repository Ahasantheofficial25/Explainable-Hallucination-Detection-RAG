import json
from datetime import datetime, timezone
from . import config

def save_report(result, filename="pipeline_results.json"):
    result = dict(result)
    result["created_at_utc"] = datetime.now(timezone.utc).isoformat()
    path = config.OUTPUT_DIR / filename
    path.write_text(json.dumps(result, ensure_ascii=False, indent=2), encoding="utf-8")
    return path
