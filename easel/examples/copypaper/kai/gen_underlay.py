"""Makes the generated underlay for the copypaper proof. This is outside easel on purpose: easel never calls an image model."""
import base64, json, os, sys, urllib.request
sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "../../../anim/studio")))
from inker import api_key, _post
HERE = os.path.dirname(os.path.abspath(__file__))
PROMPT = open(os.path.join(HERE, "prompt.txt")).read().strip()
OUT = sys.argv[1] if len(sys.argv) > 1 else os.path.join(HERE, "underlay.png")
body = json.dumps({"model": "gpt-image-2", "prompt": PROMPT, "size": "1024x1536", "quality": "medium", "n": 1}).encode()
d = _post(urllib.request.Request("https://api.openai.com/v1/images/generations", data=body, headers={"Authorization": "Bearer " + api_key(), "Content-Type": "application/json"}), tries=1)
open(OUT, "wb").write(base64.b64decode(d["data"][0]["b64_json"]))
print(json.dumps({"saved": OUT, "usage": d.get("usage")}))
