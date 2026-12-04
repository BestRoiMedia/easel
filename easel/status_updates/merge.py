"""Apply status_updates/phase*.json to spec_status.json. A bullet never moves backwards; unknown bullet text is reported."""
import json, glob, os, collections
H = os.path.dirname(os.path.abspath(__file__)); P = os.path.join(H, "..", "spec_status.json"); D = json.load(open(P))
rank = {"missing": 0, "partial": 1, "done": 2}; idx = {(s["n"], b["text"]): b for s in D["sections"] for b in s["bullets"]}; bad = []; n = 0
for f in sorted(glob.glob(os.path.join(H, "phase*.json"))):
    for u in json.load(open(f))["updates"]:
        b = idx.get((u["section"], u["text"]))
        if b is None: bad.append((os.path.basename(f), u["section"], u["text"][:50])); continue
        if rank[u["status"]] >= rank[b["status"]]: b["status"] = u["status"]; b["evidence"] = u["evidence"]; n += 1
c = collections.Counter()
for s in D["sections"]:
    s["status_counts"] = dict(collections.Counter(b["status"] for b in s["bullets"])); c.update(b["status"] for b in s["bullets"])
json.dump(D, open(P, "w"), indent=1); print("applied", n, dict(c), "unmatched", bad)
