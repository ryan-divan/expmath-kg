# -*- coding: utf-8 -*-
"""Re-queries rows whose verdict violates the hard 10-candidates structural
constraint (the response schema doesn't set minItems=10, so the model can -
rarely - emit fewer without a schema/JSON error; found 2/3,000 rows this
way, both in the `random` arm, both missing position 9 specifically).

Per ../PROMPT_llm_blueprint.md's convention: this is a hard constraint from
the prompt, not a judgment call, so a violation means the model didn't
follow instructions and warrants a re-query, not acceptance-as-is.

Retries up to MAX_ATTEMPTS times per row until a 10-candidate response is
produced, then patches predictions_{arm}[_patched].jsonl in place.

    python retry_structural_opus5.py
"""
import json

from call_opus5_max import ARMS, OUT_DIR, DATA_DIR, CANDIDATES_DIR, DATASET_FILES, call_one, load_cache, save_cache
from anthropic import AnthropicVertex

MAX_ATTEMPTS = 3


def pred_path_for(arm: str):
    patched = OUT_DIR / f"predictions_{arm}_patched.jsonl"
    return patched if patched.exists() else OUT_DIR / f"predictions_{arm}.jsonl"


def main():
    client = AnthropicVertex(project_id="brcl-cstm-r-seas-cs-alpha", region="global")

    for arm in ARMS:
        path = pred_path_for(arm)
        with open(path, "r", encoding="utf-8") as f:
            results = [json.loads(line) for line in f]

        bad_idx = [i for i, r in enumerate(results) if len(r["verdict"]["candidates"]) != 10]
        if not bad_idx:
            print(f"[{arm}] no structural violations")
            continue

        with open(CANDIDATES_DIR / DATASET_FILES[arm], "r", encoding="utf-8") as f:
            rows = [json.loads(line) for line in f]

        cache = load_cache(arm)
        for i in bad_idx:
            row = rows[i]
            print(f"[{arm}] re-querying {row['nl_id']} (had {len(results[i]['verdict']['candidates'])} candidates)")
            for attempt in range(MAX_ATTEMPTS):
                result = call_one(client, arm, row)
                n = len(result["verdict"]["candidates"]) if result["verdict"] else -1
                if n == 10:
                    print(f"  attempt {attempt + 1}: OK (10 candidates)")
                    results[i] = result
                    cache[result["id"]] = result
                    break
                print(f"  attempt {attempt + 1}: still {n} candidates, retrying")
            else:
                raise RuntimeError(f"{arm}: {row['nl_id']} still structurally invalid after {MAX_ATTEMPTS} attempts")
        save_cache(arm, cache)

        # Always write to the canonical patched filename once any patching has happened.
        out_path = OUT_DIR / f"predictions_{arm}_patched.jsonl"
        with open(out_path, "w", encoding="utf-8") as f:
            for r in results:
                f.write(json.dumps(r, ensure_ascii=False) + "\n")
        print(f"[{arm}] wrote {out_path}")


if __name__ == "__main__":
    main()
