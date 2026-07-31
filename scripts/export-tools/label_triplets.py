"""
Local GUI for labeling (anchor, closer, farther) triplets over :FORMALIZES
instances, for weakly-supervised metric learning (see metric_learning.py's
--triplets flag).

Shows three instances at a time -- an anchor plus two candidates -- and asks
which candidate is more similar to the anchor. Choices are appended as JSON
lines to an output file, one label per line, so labeling can be paused and
resumed across sessions.

Usage: python label_triplets.py [--pairs PATH] [--output PATH] [--port N]
"""

import argparse
import http.server
import json
import random
import re
import webbrowser
from datetime import datetime, timezone
from pathlib import Path
from threading import Lock
from urllib.parse import urlparse, parse_qs

REPO_ROOT = Path(__file__).resolve().parents[2]
DEFAULT_PAIRS = REPO_ROOT / "formalizes_multi_export" / "combined_pairs.json"
DEFAULT_OUTPUT = REPO_ROOT / "formalizes_labels" / "triplet_labels.jsonl"
DEFAULT_SUBGRAPHS_DIR = REPO_ROOT / "formalizes_multi_export"

# Same scaffold-macro pattern as get_features.py's _BLUEPRINT_SCAFFOLD_RE, so
# the blueprint text shown here reads the same way it does downstream.
_BLUEPRINT_SCAFFOLD_RE = re.compile(
    r"\\begin\{[^}]*\}(?:\[[^\]]*\])?"
    r"|\\end\{[^}]*\}"
    r"|\\label\{[^}]*\}"
    r"|\\lean\{[^}]*\}"
    r"|\\uses\{[^}]*\}"
    r"|\\leanok\b"
)


def clean_blueprint_text(text):
    return _BLUEPRINT_SCAFFOLD_RE.sub(" ", text or "").strip()


def load_group_structure(subgraphs_dir):
    """
    Load every <subgraphs_dir>/*/subgraphs.json (export_subgraphs.py's raw
    output -- one NLE plus its FORMALIZES group of FLEs and the DEPENDS_ON
    edges among them) and index by NLE domain id, so the labeling GUI can
    recreate that cluster instead of only showing flat text. Subdirectories
    are discovered rather than named explicitly, so newly exported datasets
    show up with no code change.

    export_subgraphs.py's node/edge ids are Neo4j elementId()s, a different
    namespace from the "properties.id" domain ids used everywhere else in
    this pipeline (pairs.json, features.csv, the informalized-text cache) --
    edges are remapped through each subgraph's own FLE list to line up with
    those domain ids.
    """
    by_nl_id = {}
    for entry in sorted(Path(subgraphs_dir).iterdir()):
        path = entry / "subgraphs.json"
        if not path.exists():
            continue
        with open(path, encoding="utf-8") as f:
            subgraphs = json.load(f)
        for sub in subgraphs:
            nl_id = sub["natural_language_entity"]["properties"].get("id")
            fles_raw = sub.get("formal_language_entities", [])
            elementid_to_domainid = {fl["id"]: fl["properties"].get("id") for fl in fles_raw}

            fles = [
                {"id": fl["properties"]["id"], "name": fl["properties"].get("name"), "fqname": fl["properties"].get("fqname")}
                for fl in fles_raw
                if fl["properties"].get("id")
            ]
            edges = []
            for e in sub.get("depends_on_edges", []):
                src = elementid_to_domainid.get(e["startId"])
                dst = elementid_to_domainid.get(e["endId"])
                if src and dst:
                    edges.append({"source": src, "target": dst})

            if nl_id:
                by_nl_id[nl_id] = {"fles": fles, "edges": edges}
    return by_nl_id


class TripletStore:
    def __init__(self, pairs_path, output_path, subgraphs_dir=None):
        self.output_path = Path(output_path)
        self.lock = Lock()

        with open(pairs_path, encoding="utf-8") as f:
            pairs = json.load(f)

        group_by_nl_id = {}
        if subgraphs_dir:
            group_by_nl_id = load_group_structure(subgraphs_dir)

        self.by_id = {}
        self.ids_by_db = {}
        for pair in pairs:
            db = pair.get("source_database", "unknown")
            nl = pair["natural_language_entity"]["properties"]
            fl = pair["formal_language_entity"]["properties"]
            # Derived from (nl_id, fl_id) rather than the FORMALIZES relationship's
            # own Neo4j elementId -- see get_features.py's matching comment: elementId
            # embeds the database's internal UUID, which changes on every
            # drop/recreate (re-import), silently orphaning previously-labeled
            # instance_ids. nl/fl "id" properties are stable content-derived keys.
            instance_id = f"{nl.get('id')}::{fl.get('id')}"
            group = group_by_nl_id.get(nl.get("id"), {"fles": [], "edges": []})
            self.by_id[instance_id] = {
                "instance_id": instance_id,
                "source_database": db,
                "nl_title": nl.get("title"),
                "nl_subkind": nl.get("subkind") or nl.get("kind"),
                "nl_content_raw": nl.get("content", ""),
                "nl_content_rendered": clean_blueprint_text(nl.get("content", "")),
                "nl_labels": nl.get("labels", []),
                "nl_uses_count": len(nl.get("uses", []) or []),
                "fl_name": fl.get("name"),
                "fl_fqname": fl.get("fqname"),
                "fl_module": fl.get("module"),
                "fl_kind": fl.get("kind"),
                "fl_content": fl.get("content", ""),
                "fl_dependency_count": fl.get("dependency_count", 0),
                "cluster": {
                    "focus_fl_id": fl.get("id"),
                    "fles": group["fles"],
                    "edges": group["edges"],
                },
            }
            self.ids_by_db.setdefault(db, []).append(instance_id)

        self.all_ids = list(self.by_id.keys())
        self.databases_present = sorted(self.ids_by_db)

        self.total_labeled = 0
        self.count_by_db = {db: 0 for db in self.databases_present}
        if self.output_path.exists():
            with open(self.output_path, encoding="utf-8") as f:
                for line in f:
                    line = line.strip()
                    if not line:
                        continue
                    record = json.loads(line)
                    self.total_labeled += 1
                    anchor = self.by_id.get(record.get("anchor_instance_id"))
                    if anchor:
                        db = anchor["source_database"]
                        self.count_by_db[db] = self.count_by_db.get(db, 0) + 1

    def sample_triple(self, database=None):
        pool = self.ids_by_db.get(database, []) if database else self.all_ids
        if len(pool) < 3:
            pool = self.all_ids
        ids = random.sample(pool, 3)
        anchor_id, b_id, c_id = ids
        return {
            "anchor": self.by_id[anchor_id],
            "b": self.by_id[b_id],
            "c": self.by_id[c_id],
        }

    def stats(self):
        return {
            "total_labeled": self.total_labeled,
            "total_instances": len(self.all_ids),
            "by_database": self.count_by_db,
        }

    def add_label(self, anchor_id, b_id, c_id, choice):
        if anchor_id not in self.by_id or b_id not in self.by_id or c_id not in self.by_id:
            raise ValueError("unknown instance id in label")
        if choice not in ("B", "C", "skip"):
            raise ValueError(f"invalid choice: {choice!r}")

        record = {
            "anchor_instance_id": anchor_id,
            "b_instance_id": b_id,
            "c_instance_id": c_id,
            "choice": choice,
            "labeled_at": datetime.now(timezone.utc).isoformat(),
        }
        with self.lock:
            with open(self.output_path, "a", encoding="utf-8") as f:
                f.write(json.dumps(record) + "\n")
            self.total_labeled += 1
            db = self.by_id[anchor_id]["source_database"]
            self.count_by_db[db] = self.count_by_db.get(db, 0) + 1
        return self.stats()


def make_handler(store):
    class Handler(http.server.BaseHTTPRequestHandler):
        def log_message(self, fmt, *args):
            pass

        def _send_json(self, payload, status=200):
            body = json.dumps(payload).encode("utf-8")
            self.send_response(status)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)

        def do_GET(self):
            parsed = urlparse(self.path)
            if parsed.path == "/":
                body = INDEX_HTML.encode("utf-8")
                self.send_response(200)
                self.send_header("Content-Type", "text/html; charset=utf-8")
                self.send_header("Content-Length", str(len(body)))
                self.end_headers()
                self.wfile.write(body)
            elif parsed.path == "/api/triple":
                qs = parse_qs(parsed.query)
                database = (qs.get("database") or [None])[0]
                if database == "all":
                    database = None
                self._send_json(store.sample_triple(database))
            elif parsed.path == "/api/stats":
                self._send_json(store.stats())
            elif parsed.path == "/api/meta":
                self._send_json({"databases": store.databases_present})
            else:
                self._send_json({"error": "not found"}, status=404)

        def do_POST(self):
            parsed = urlparse(self.path)
            if parsed.path != "/api/label":
                self._send_json({"error": "not found"}, status=404)
                return
            length = int(self.headers.get("Content-Length", 0))
            body = json.loads(self.rfile.read(length) or b"{}")
            try:
                stats = store.add_label(
                    body["anchor_instance_id"], body["b_instance_id"], body["c_instance_id"], body["choice"]
                )
            except (KeyError, ValueError) as exc:
                self._send_json({"error": str(exc)}, status=400)
                return
            self._send_json({"ok": True, **stats})

    return Handler


INDEX_HTML = """<!doctype html>
<html>
<head>
<meta charset="utf-8">
<title>Triplet labeling</title>
<link rel="stylesheet" href="https://cdn.jsdelivr.net/npm/katex@0.16.11/dist/katex.min.css">
<script defer src="https://cdn.jsdelivr.net/npm/katex@0.16.11/dist/katex.min.js"></script>
<script defer src="https://cdn.jsdelivr.net/npm/katex@0.16.11/dist/contrib/auto-render.min.js"></script>
<style>
:root{
  --bg:#eef2f0; --surface:#ffffff; --surface-2:#e2e9e8; --ink:#172422; --muted:#56655f;
  --accent:#0e7c66; --accent-soft:#d8ece6; --line:#ccd8d3; --warn:#a1521b; --warn-soft:#f3e1d2;
  --serif:"Iowan Old Style","Palatino Linotype",Palatino,"Book Antiqua",Georgia,serif;
  --mono:ui-monospace,"SF Mono","JetBrains Mono",Menlo,Consolas,monospace;
  --db-brownian-motion:#2a78d6; --db-ergodic-theory:#eda100; --db-localic-caratheodory-extensions:#1baf7a;
  --db-carleson:#8759c9; --db-equational-theories:#c9477a; --db-pfr:#3aa8a1; --db-sphere-eversion:#b08c1f;
}
@media (prefers-color-scheme: dark){
  :root{
    --bg:#0c1412; --surface:#121c19; --surface-2:#182521; --ink:#e6efec; --muted:#93a29c;
    --accent:#3fd6ae; --accent-soft:#163a30; --line:#253531; --warn:#e2934f; --warn-soft:#3a2413;
    --db-brownian-motion:#3987e5; --db-ergodic-theory:#c98500; --db-localic-caratheodory-extensions:#199e70;
    --db-carleson:#a685dd; --db-equational-theories:#de6c96; --db-pfr:#4fc2ba; --db-sphere-eversion:#d1ab3f;
  }
}
*{box-sizing:border-box;}
body{margin:0; background:var(--bg); color:var(--ink); font-family:var(--serif); line-height:1.5;}
.wrap{max-width:1180px; margin:0 auto; padding:2rem 1.5rem 4rem;}
header{display:flex; justify-content:space-between; align-items:flex-end; flex-wrap:wrap; gap:1rem; border-bottom:2px solid var(--ink); padding-bottom:1.1rem; margin-bottom:1.6rem;}
.eyebrow{font-family:var(--mono); font-size:0.72rem; letter-spacing:0.14em; text-transform:uppercase; color:var(--accent); margin:0 0 0.4rem;}
h1{font-size:1.6rem; margin:0; font-weight:600;}
.controls{display:flex; align-items:center; gap:0.8rem; font-family:var(--mono); font-size:0.82rem; color:var(--muted);}
select{font-family:var(--mono); font-size:0.82rem; padding:0.35rem 0.5rem; border-radius:5px; border:1px solid var(--line); background:var(--surface); color:var(--ink);}
.progress{font-family:var(--mono); font-size:0.85rem;}
.progress b{color:var(--accent);}
.anchor-card, .cand-card{background:var(--surface); border:1px solid var(--line); border-radius:8px; padding:1.1rem 1.3rem;}
.anchor-card{border-color:var(--accent); border-width:2px; margin-bottom:1.2rem;}
.tag{font-family:var(--mono); font-size:0.68rem; letter-spacing:0.08em; text-transform:uppercase; color:var(--accent); margin-bottom:0.4rem; display:block;}
.dbchip{display:inline-flex; align-items:center; gap:0.4rem; font-family:var(--mono); font-size:0.72rem; padding:0.15rem 0.55rem; border-radius:4px; background:var(--surface-2); border:1px solid var(--line); margin-bottom:0.7rem;}
.dbdot{width:0.55rem; height:0.55rem; border-radius:2px;}
.nl-title{font-weight:700; font-size:1.05rem; margin:0 0 0.3rem;}
.nl-subkind{font-family:var(--mono); font-size:0.72rem; color:var(--muted); text-transform:uppercase; letter-spacing:0.04em;}
.nl-rendered{margin:0.4rem 0 0.4rem; font-size:0.95rem;}
.section-label{font-family:var(--mono); font-size:0.68rem; text-transform:uppercase; letter-spacing:0.04em; color:var(--muted); margin:0.6rem 0 0.15rem;}
.fl-line{font-family:var(--mono); font-size:0.82rem; color:var(--muted); margin-bottom:0.15rem;}
.fl-line b{color:var(--ink);}
details{margin-top:0.5rem;}
summary{font-family:var(--mono); font-size:0.72rem; color:var(--accent); cursor:pointer;}
pre{white-space:pre-wrap; font-family:var(--mono); font-size:0.78rem; background:var(--surface-2); padding:0.6rem 0.8rem; border-radius:5px; margin:0.4rem 0 0; max-height:260px; overflow:auto;}
.stats-line{font-family:var(--mono); font-size:0.72rem; color:var(--muted); margin-top:0.6rem;}
.cluster-box{margin:0.7rem 0 0.3rem;}
.cluster-title{font-family:var(--mono); font-size:0.68rem; text-transform:uppercase; letter-spacing:0.04em; color:var(--muted); margin-bottom:0.3rem;}
.cluster-svg{display:block; background:var(--surface-2); border-radius:6px;}
.cluster-node-focus{fill:var(--accent); stroke:var(--surface); stroke-width:1.5;}
.cluster-node-sibling{fill:var(--muted); stroke:var(--surface); stroke-width:1.5; opacity:0.75;}
.cluster-edge{stroke:var(--line); stroke-width:1.2;}
.cluster-note{font-family:var(--mono); font-size:0.74rem; color:var(--muted); margin:0.5rem 0 0;}
.candidates{display:grid; grid-template-columns:1fr 1fr; gap:1.2rem;}
@media (max-width:760px){.candidates{grid-template-columns:1fr;}}
.cand-card{cursor:pointer; transition:border-color .1s, background .1s; position:relative;}
.cand-card:hover{border-color:var(--accent); background:var(--accent-soft);}
.pick-btn{
  margin-top:0.8rem; width:100%; font-family:var(--mono); font-size:0.85rem; font-weight:600;
  padding:0.6rem; border-radius:6px; border:1px solid var(--accent); background:var(--surface);
  color:var(--accent); cursor:pointer;
}
.pick-btn:hover{background:var(--accent); color:var(--surface);}
.key{font-family:var(--mono); background:var(--surface-2); border:1px solid var(--line); border-radius:3px; padding:0 0.35rem;}
.footerbar{display:flex; justify-content:space-between; align-items:center; margin-top:1.4rem; flex-wrap:wrap; gap:0.8rem;}
.skipbtn{font-family:var(--mono); font-size:0.8rem; color:var(--muted); background:none; border:1px solid var(--line); border-radius:6px; padding:0.45rem 0.9rem; cursor:pointer;}
.skipbtn:hover{color:var(--ink); border-color:var(--muted);}
.hint{font-family:var(--mono); font-size:0.76rem; color:var(--muted);}
</style>
</head>
<body>
<div class="wrap">
  <header>
    <div>
      <p class="eyebrow">:FORMALIZES triplet labeling</p>
      <h1>Which is closer to the anchor?</h1>
    </div>
    <div class="controls">
      <label>database
        <select id="dbFilter">
          <option value="all">all</option>
        </select>
      </label>
      <span class="progress" id="progress">-</span>
    </div>
  </header>

  <div id="anchorSlot"></div>
  <div class="candidates" id="candSlot"></div>

  <div class="footerbar">
    <button class="skipbtn" id="skipBtn">Skip / can't tell (S)</button>
    <span class="hint">Click a card, or press <span class="key">&larr;</span>/<span class="key">1</span> for left, <span class="key">&rarr;</span>/<span class="key">2</span> for right, <span class="key">S</span> to skip.</span>
  </div>
</div>

<script>
let current = null;

function dbChip(db) {
  return `<span class="dbchip"><span class="dbdot" style="background:var(--db-${db}, var(--muted))"></span>${escapeHtml(db)}</span>`;
}

const KATEX_DELIMITERS = [
  {left: "$$", right: "$$", display: true},
  {left: "\\[", right: "\\]", display: true},
  {left: "\\(", right: "\\)", display: false},
  {left: "$", right: "$", display: false},
];

function renderMathIn(el) {
  if (window.renderMathInElement) {
    window.renderMathInElement(el, {delimiters: KATEX_DELIMITERS, throwOnError: false});
  }
}

function renderEntity(e, idSuffix) {
  const title = e.nl_title ? `<div class="nl-title">${escapeHtml(e.nl_title)}</div>` : '';
  return `
    ${dbChip(e.source_database)}
    <div class="nl-subkind">${escapeHtml(e.nl_subkind || '')}</div>
    ${title}
    <div class="section-label">NL statement (rendered)</div>
    <div class="nl-rendered" id="nlRendered-${idSuffix}">${escapeHtml(e.nl_content_rendered)}</div>
    <details>
      <summary>Show raw TeX</summary>
      <pre>${escapeHtml(e.nl_content_raw)}</pre>
    </details>
    <div class="fl-line"><b>${escapeHtml(e.fl_fqname || e.fl_name || '')}</b></div>
    <div class="fl-line">${escapeHtml(e.fl_module || '')} &middot; ${escapeHtml(e.fl_kind || '')} &middot; ${e.fl_dependency_count} deps &middot; ${e.nl_uses_count} uses</div>
    ${renderClusterSVG(e.cluster || {fles: [], edges: []}, idSuffix)}
    <div class="section-label">FL declaration (raw Lean)</div>
    <pre>${escapeHtml(e.fl_content || '')}</pre>
  `;
}

function renderClusterSVG(cluster, idSuffix) {
  const fles = cluster.fles || [];
  const edges = cluster.edges || [];
  if (fles.length <= 1) {
    return `<div class="cluster-note">Sole declaration formalizing this statement (no sibling FL group to show).</div>`;
  }

  const W = 220, H = 200, cx = W / 2, cy = H / 2 - 4, r = Math.min(W, H) / 2 - 30;
  const idToPos = {};
  fles.forEach((fl, i) => {
    const angle = (i / fles.length) * 2 * Math.PI - Math.PI / 2;
    idToPos[fl.id] = { x: cx + r * Math.cos(angle), y: cy + r * Math.sin(angle), fl };
  });

  const markerId = 'arrow-' + idSuffix;
  let edgeSvg = '';
  edges.forEach(e => {
    const s = idToPos[e.source], t = idToPos[e.target];
    if (!s || !t) return;
    edgeSvg += `<line class="cluster-edge" x1="${s.x.toFixed(1)}" y1="${s.y.toFixed(1)}" x2="${t.x.toFixed(1)}" y2="${t.y.toFixed(1)}" marker-end="url(#${markerId})"></line>`;
  });

  let nodeSvg = '';
  Object.values(idToPos).forEach(p => {
    const isFocus = p.fl.id === cluster.focus_fl_id;
    const label = escapeHtml(p.fl.fqname || p.fl.name || '');
    const cls = isFocus ? 'cluster-node-focus' : 'cluster-node-sibling';
    nodeSvg += `<circle class="${cls}" cx="${p.x.toFixed(1)}" cy="${p.y.toFixed(1)}" r="${isFocus ? 7 : 5}"><title>${label}</title></circle>`;
  });

  return `
    <div class="cluster-box">
      <div class="cluster-title">Formalization cluster &mdash; ${fles.length} declarations formalize this statement, ${edges.length} DEPENDS_ON edge(s) among them (highlighted node is this one)</div>
      <svg class="cluster-svg" width="${W}" height="${H}" viewBox="0 0 ${W} ${H}">
        <defs>
          <marker id="${markerId}" viewBox="0 0 8 8" refX="7" refY="4" markerWidth="5" markerHeight="5" orient="auto-start-reverse">
            <path d="M0,0 L8,4 L0,8 z" fill="var(--muted)"></path>
          </marker>
        </defs>
        ${edgeSvg}
        ${nodeSvg}
      </svg>
    </div>
  `;
}

function escapeHtml(s) {
  return (s || '').replace(/[&<>"']/g, c => ({'&':'&amp;','<':'&lt;','>':'&gt;','"':'&quot;',"'":'&#39;'}[c]));
}

async function loadStats() {
  const stats = await (await fetch('/api/stats')).json();
  document.getElementById('progress').innerHTML = `<b>${stats.total_labeled}</b> labeled of ${stats.total_instances} instances`;
}

async function loadNext() {
  const db = document.getElementById('dbFilter').value;
  current = await (await fetch('/api/triple?database=' + encodeURIComponent(db))).json();
  document.getElementById('anchorSlot').innerHTML = `<div class="anchor-card"><span class="tag">Anchor</span>${renderEntity(current.anchor, 'anchor')}</div>`;
  document.getElementById('candSlot').innerHTML = `
    <div class="cand-card" id="candB"><span class="tag">Option 1</span>${renderEntity(current.b, 'b')}<button class="pick-btn" data-choice="B">This one is closer &larr;/1</button></div>
    <div class="cand-card" id="candC"><span class="tag">Option 2</span>${renderEntity(current.c, 'c')}<button class="pick-btn" data-choice="C">This one is closer &rarr;/2</button></div>
  `;
  document.querySelectorAll('.pick-btn').forEach(btn => btn.addEventListener('click', e => { e.stopPropagation(); choose(btn.dataset.choice); }));
  // Scrolling/selecting the raw Lean block or toggling the raw-TeX dropdown
  // shouldn't register as picking that candidate.
  document.querySelectorAll('.cand-card pre, .cand-card details').forEach(d => d.addEventListener('click', e => e.stopPropagation()));
  document.getElementById('candB').addEventListener('click', () => choose('B'));
  document.getElementById('candC').addEventListener('click', () => choose('C'));
  ['nlRendered-anchor', 'nlRendered-b', 'nlRendered-c'].forEach(id => {
    const el = document.getElementById(id);
    if (el) renderMathIn(el);
  });
}

async function choose(choice) {
  if (!current) return;
  await fetch('/api/label', {
    method: 'POST',
    headers: {'Content-Type': 'application/json'},
    body: JSON.stringify({
      anchor_instance_id: current.anchor.instance_id,
      b_instance_id: current.b.instance_id,
      c_instance_id: current.c.instance_id,
      choice: choice,
    }),
  });
  await loadStats();
  await loadNext();
}

document.getElementById('skipBtn').addEventListener('click', () => choose('skip'));
document.getElementById('dbFilter').addEventListener('change', loadNext);

document.addEventListener('keydown', e => {
  if (e.target.tagName === 'SELECT') return;
  if (e.key === 'ArrowLeft' || e.key === '1') choose('B');
  else if (e.key === 'ArrowRight' || e.key === '2') choose('C');
  else if (e.key.toLowerCase() === 's') choose('skip');
});

async function initDbFilter() {
  const sel = document.getElementById('dbFilter');
  const meta = await (await fetch('/api/meta')).json();
  meta.databases.forEach(db => {
    const opt = document.createElement('option');
    opt.value = db; opt.textContent = db;
    sel.appendChild(opt);
  });
}

(async function init() {
  await initDbFilter();
  await loadStats();
  await loadNext();
})();
</script>
</body>
</html>
"""


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--pairs", default=str(DEFAULT_PAIRS), help="Path to combined_pairs.json (or any get_pairs.py-style pairs file)")
    parser.add_argument("--output", default=str(DEFAULT_OUTPUT), help="Path to append labeled triplets (JSONL)")
    parser.add_argument(
        "--subgraphs-dir", default=str(DEFAULT_SUBGRAPHS_DIR),
        help="Directory containing <database>/subgraphs.json (export_subgraphs.py's raw output) for "
        "each database, used to recreate each instance's FORMALIZES-group/DEPENDS_ON cluster. "
        "Pass an empty string to skip loading these and hide the cluster diagram.",
    )
    parser.add_argument("--port", type=int, default=8765)
    parser.add_argument("--no-browser", action="store_true", help="Don't auto-open a browser tab")
    args = parser.parse_args()

    store = TripletStore(args.pairs, args.output, subgraphs_dir=args.subgraphs_dir or None)
    print(f"Loaded {len(store.all_ids)} instances; {store.total_labeled} already labeled in {args.output}")

    server = http.server.ThreadingHTTPServer(("127.0.0.1", args.port), make_handler(store))
    url = f"http://127.0.0.1:{args.port}/"
    print(f"Serving at {url}  (Ctrl-C to stop)")
    if not args.no_browser:
        webbrowser.open(url)
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        pass
    finally:
        server.server_close()


if __name__ == "__main__":
    main()
