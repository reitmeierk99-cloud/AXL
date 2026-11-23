"""Cross-check measured exposure and archived, fresh and reloaded endpoints."""
import json
from pathlib import Path
import sys

out = Path(sys.argv[1])
archived,fresh,loaded = [json.loads((out/name).read_bytes()) for name in ("archived.json","fresh.json","reloaded.json")]
assert archived["counts"] == dict(gained=4,lost=2,unchanged_pass=18,unchanged_fail=8)
assert fresh["rows"] == loaded["rows"] and fresh["model_digests"] == loaded["model_digests"]
print("ARCHIVED",archived["counts"],"FRESH",fresh["counts"])
for arm,rows in (("baseline",132),("candidate",351)):
    study = json.loads((out/"run"/arm/"study.json").read_bytes())
    for check in study["development"]:
        exposure = check["exposure"]
        epochs,remaining = divmod(check["step"],(rows+1)//2)
        assert sum(c["examples"] for c in exposure.values()) == epochs*rows + remaining*2
        assert all(c["scored_tokens"]>=c["examples"] for c in exposure.values())
    print("EXPOSURE",arm,json.dumps(study["development"][-1]["exposure"]))
