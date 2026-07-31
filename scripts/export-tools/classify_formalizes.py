"""
Local GUI for classifying :FORMALIZES pairs (NaturalLanguageEntity <-
FormalLanguageEntity) as FORMALIZES, WEAKLY_FORMALIZES, or NEITHER.

Shows one pair at a time -- the rendered NL statement (with raw TeX available
on demand), the FL declaration's raw Lean source, and (when available) the
sibling-FLE DEPENDS_ON cluster for that NL node, which is the same signal
resolve_formalization_dependencies.cypher uses to auto-demote an edge to
WEAKLY_FORMALIZES. Choices are appended as JSON lines to an output file, one
label per line (last one wins per instance), so classifying can be paused
and resumed across sessions.

Usage: python classify_formalizes.py [--pairs PATH] [--output PATH] [--port N]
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
DEFAULT_OUTPUT = REPO_ROOT / "formalizes_labels" / "formalizes_classifications.jsonl"
DEFAULT_SUBGRAPHS_DIR = REPO_ROOT / "formalizes_multi_export"

LABELS = ("FORMALIZES", "WEAKLY_FORMALIZES", "NEITHER")

ORDER_MODES = ("random", "clustered")
DEFAULT_ORDER_MODE = "clustered"

# Blueprint scaffold macros (\begin{...}, \label{...}, \lean{...}, \uses{...},
# \leanok) stripped only for the rendered-prose view -- the raw TeX view
# below always shows the unmodified source, macros included.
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
    edges among them) and index by NLE domain id, so the classifier can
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


class ClassificationStore:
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
                "nl_id": nl.get("id"),
                "nl_title": nl.get("title"),
                "nl_subkind": nl.get("subkind") or nl.get("kind"),
                "nl_content_raw": nl.get("content", ""),
                "nl_content_rendered": clean_blueprint_text(nl.get("content", "")),
                "fl_name": fl.get("name"),
                "fl_fqname": fl.get("fqname"),
                "fl_module": fl.get("module"),
                "fl_kind": fl.get("kind"),
                "fl_content": fl.get("content", ""),
                "fl_dependency_count": fl.get("dependency_count", 0),
                "fl_group_size": pair.get("fl_group_size", 1),
                "cluster": {
                    "focus_fl_id": fl.get("id"),
                    "fles": group["fles"],
                    "edges": group["edges"],
                },
            }
            self.ids_by_db.setdefault(db, []).append(instance_id)

        # Two base orderings, each computed once at startup so navigation
        # stays stable for the life of the running server:
        # - "clustered": NL groups in random order, but each group's own
        #   FORMALIZES candidates stay adjacent -- lets you compare siblings
        #   competing to formalize the same statement back-to-back.
        # - "random": every pair shuffled independently, ignoring grouping.
        groups = {}
        for instance_id, rec in self.by_id.items():
            groups.setdefault(rec["nl_id"], []).append(instance_id)
        for group_ids in groups.values():
            group_ids.sort(key=lambda i: self.by_id[i]["fl_name"] or "")

        shuffled_group_keys = list(groups)
        random.shuffle(shuffled_group_keys)
        clustered_order = [i for key in shuffled_group_keys for i in groups[key]]

        random_order = list(self.by_id)
        random.shuffle(random_order)

        db_membership = {db: set(ids) for db, ids in self.ids_by_db.items()}
        self.orders = {"clustered": clustered_order, "random": random_order}
        self.ordered_by_mode = {
            mode: {"all": order, **{db: [i for i in order if i in idset] for db, idset in db_membership.items()}}
            for mode, order in self.orders.items()
        }
        self.databases_present = sorted(db_membership)

        self.labels = {}  # instance_id -> {label, notes, labeled_at}
        if self.output_path.exists():
            with open(self.output_path, encoding="utf-8") as f:
                for line in f:
                    line = line.strip()
                    if not line:
                        continue
                    record = json.loads(line)
                    self.labels[record["instance_id"]] = record

    def pool(self, database=None, mode=DEFAULT_ORDER_MODE):
        by_db = self.ordered_by_mode.get(mode, self.ordered_by_mode[DEFAULT_ORDER_MODE])
        if database and database != "all":
            return by_db.get(database, [])
        return by_db["all"]

    def get_at(self, index, database=None, mode=DEFAULT_ORDER_MODE):
        pool = self.pool(database, mode)
        if not pool:
            return None
        index = max(0, min(index, len(pool) - 1))
        instance_id = pool[index]
        return {
            "instance": self.by_id[instance_id],
            "existing_label": self.labels.get(instance_id),
            "index": index,
            "total": len(pool),
        }

    def next_unlabeled_index(self, start_index, database=None, mode=DEFAULT_ORDER_MODE):
        pool = self.pool(database, mode)
        for offset in range(1, len(pool) + 1):
            idx = (start_index + offset) % len(pool)
            if pool[idx] not in self.labels or not self.labels[pool[idx]].get("label"):
                return idx
        return start_index

    def stats(self, database=None):
        pool = self.pool(database)
        by_label = {label: 0 for label in LABELS}
        labeled = 0
        for instance_id in pool:
            record = self.labels.get(instance_id)
            if record and record.get("label"):
                labeled += 1
                by_label[record["label"]] = by_label.get(record["label"], 0) + 1
        return {"total_instances": len(pool), "total_labeled": labeled, "by_label": by_label}

    def add_label(self, instance_id, label, notes=""):
        if instance_id not in self.by_id:
            raise ValueError("unknown instance id")
        if label is not None and label not in LABELS:
            raise ValueError(f"invalid label: {label!r}")

        record = {
            "instance_id": instance_id,
            "label": label,
            "notes": notes or "",
            "labeled_at": datetime.now(timezone.utc).isoformat(),
        }
        with self.lock:
            with open(self.output_path, "a", encoding="utf-8") as f:
                f.write(json.dumps(record) + "\n")
            self.labels[instance_id] = record
        return record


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
            qs = parse_qs(parsed.query)
            database = (qs.get("database") or [None])[0]
            mode = (qs.get("mode") or [DEFAULT_ORDER_MODE])[0]
            if mode not in ORDER_MODES:
                mode = DEFAULT_ORDER_MODE

            if parsed.path == "/":
                body = INDEX_HTML.encode("utf-8")
                self.send_response(200)
                self.send_header("Content-Type", "text/html; charset=utf-8")
                self.send_header("Content-Length", str(len(body)))
                self.end_headers()
                self.wfile.write(body)
            elif parsed.path == "/api/instance":
                index = int((qs.get("index") or [0])[0])
                result = store.get_at(index, database, mode)
                if result is None:
                    self._send_json({"error": "no instances"}, status=404)
                else:
                    self._send_json(result)
            elif parsed.path == "/api/next-unlabeled":
                index = int((qs.get("index") or [0])[0])
                self._send_json({"index": store.next_unlabeled_index(index, database, mode)})
            elif parsed.path == "/api/stats":
                self._send_json(store.stats(database))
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
                record = store.add_label(body["instance_id"], body.get("label"), body.get("notes", ""))
            except (KeyError, ValueError) as exc:
                self._send_json({"error": str(exc)}, status=400)
                return
            self._send_json({"ok": True, "record": record})

    return Handler


INDEX_HTML = """<!doctype html>
<html>
<head>
<meta charset="utf-8">
<title>FORMALIZES classification</title>
<link rel="stylesheet" href="https://cdn.jsdelivr.net/npm/katex@0.16.11/dist/katex.min.css">
<script defer src="https://cdn.jsdelivr.net/npm/katex@0.16.11/dist/katex.min.js"></script>
<script defer src="https://cdn.jsdelivr.net/npm/katex@0.16.11/dist/contrib/auto-render.min.js"></script>
<style>
:root{
  --bg:#eef2f0; --surface:#ffffff; --surface-2:#e2e9e8; --ink:#172422; --muted:#56655f;
  --accent:#0e7c66; --accent-soft:#d8ece6; --line:#ccd8d3; --warn:#a1521b; --warn-soft:#f3e1d2;
  --serif:"Iowan Old Style","Palatino Linotype",Palatino,"Book Antiqua",Georgia,serif;
  --mono:ui-monospace,"SF Mono","JetBrains Mono",Menlo,Consolas,monospace;
  --formalizes:#0e7c66; --weak:#c98500; --neither:#a1521b;
  --db-brownian-motion:#2a78d6; --db-ergodic-theory:#eda100; --db-localic-caratheodory-extensions:#1baf7a;
  --db-carleson:#8759c9; --db-equational-theories:#c9477a; --db-pfr:#3aa8a1; --db-sphere-eversion:#b08c1f;
}
@media (prefers-color-scheme: dark){
  :root{
    --bg:#0c1412; --surface:#121c19; --surface-2:#182521; --ink:#e6efec; --muted:#93a29c;
    --accent:#3fd6ae; --accent-soft:#163a30; --line:#253531; --warn:#e2934f; --warn-soft:#3a2413;
    --formalizes:#3fd6ae; --weak:#e2b23f; --neither:#e2934f;
    --db-brownian-motion:#3987e5; --db-ergodic-theory:#c98500; --db-localic-caratheodory-extensions:#199e70;
    --db-carleson:#a685dd; --db-equational-theories:#de6c96; --db-pfr:#4fc2ba; --db-sphere-eversion:#d1ab3f;
  }
}
*{box-sizing:border-box;}
body{margin:0; background:var(--bg); color:var(--ink); font-family:var(--serif); line-height:1.5;}
.wrap{max-width:980px; margin:0 auto; padding:2rem 1.5rem 4rem;}
header{display:flex; justify-content:space-between; align-items:flex-end; flex-wrap:wrap; gap:1rem; border-bottom:2px solid var(--ink); padding-bottom:1.1rem; margin-bottom:1.6rem;}
.eyebrow{font-family:var(--mono); font-size:0.72rem; letter-spacing:0.14em; text-transform:uppercase; color:var(--accent); margin:0 0 0.4rem;}
h1{font-size:1.6rem; margin:0; font-weight:600;}
.controls{display:flex; align-items:center; gap:0.8rem; font-family:var(--mono); font-size:0.82rem; color:var(--muted); flex-wrap:wrap;}
select{font-family:var(--mono); font-size:0.82rem; padding:0.35rem 0.5rem; border-radius:5px; border:1px solid var(--line); background:var(--surface); color:var(--ink);}
.progress{font-family:var(--mono); font-size:0.85rem;}
.progress b{color:var(--accent);}
.navbar{display:flex; align-items:center; gap:0.6rem; margin-bottom:1.2rem; font-family:var(--mono); font-size:0.82rem;}
.navbtn{font-family:var(--mono); font-size:0.82rem; color:var(--ink); background:var(--surface); border:1px solid var(--line); border-radius:6px; padding:0.4rem 0.8rem; cursor:pointer;}
.navbtn:hover{border-color:var(--accent);}
.pos{color:var(--muted);}
.card{background:var(--surface); border:1px solid var(--line); border-radius:8px; padding:1.2rem 1.4rem;}
.tag{font-family:var(--mono); font-size:0.68rem; letter-spacing:0.08em; text-transform:uppercase; color:var(--accent); margin-bottom:0.4rem; display:block;}
.dbchip{display:inline-flex; align-items:center; gap:0.4rem; font-family:var(--mono); font-size:0.72rem; padding:0.15rem 0.55rem; border-radius:4px; background:var(--surface-2); border:1px solid var(--line); margin-bottom:0.7rem;}
.dbdot{width:0.55rem; height:0.55rem; border-radius:2px;}
.groupchip{display:inline-flex; align-items:center; font-family:var(--mono); font-size:0.72rem; padding:0.15rem 0.55rem; border-radius:4px; background:var(--accent-soft); color:var(--accent); margin-left:0.5rem;}
.nl-title{font-weight:700; font-size:1.1rem; margin:0 0 0.3rem;}
.nl-subkind{font-family:var(--mono); font-size:0.72rem; color:var(--muted); text-transform:uppercase; letter-spacing:0.04em;}
.section-label{font-family:var(--mono); font-size:0.68rem; text-transform:uppercase; letter-spacing:0.04em; color:var(--muted); margin:0.8rem 0 0.2rem;}
.fl-line{font-family:var(--mono); font-size:0.82rem; color:var(--muted); margin-bottom:0.15rem;}
.fl-line b{color:var(--ink);}
details{margin-top:0.5rem;}
summary{font-family:var(--mono); font-size:0.72rem; color:var(--accent); cursor:pointer;}
pre{white-space:pre-wrap; font-family:var(--mono); font-size:0.78rem; background:var(--surface-2); padding:0.6rem 0.8rem; border-radius:5px; margin:0.4rem 0 0; max-height:340px; overflow:auto;}
pre.nl-content{font-size:0.9rem; max-height:260px;}
.nl-rendered{font-size:1rem; margin:0.2rem 0 0;}
.cluster-box{margin:0.7rem 0 0.3rem;}
.cluster-title{font-family:var(--mono); font-size:0.68rem; text-transform:uppercase; letter-spacing:0.04em; color:var(--muted); margin-bottom:0.3rem;}
.cluster-svg{display:block; background:var(--surface-2); border-radius:6px;}
.cluster-node-focus{fill:var(--accent); stroke:var(--surface); stroke-width:1.5;}
.cluster-node-sibling{fill:var(--muted); stroke:var(--surface); stroke-width:1.5; opacity:0.75;}
.cluster-edge{stroke:var(--line); stroke-width:1.2;}
.cluster-note{font-family:var(--mono); font-size:0.74rem; color:var(--muted); margin:0.5rem 0 0;}
.classify-row{display:flex; gap:0.6rem; margin-top:1.2rem; flex-wrap:wrap; align-items:center;}
.classify-btn{font-family:var(--mono); font-size:0.85rem; font-weight:600; padding:0.6rem 1rem; border-radius:6px; border:2px solid var(--line); background:var(--surface); color:var(--ink); cursor:pointer;}
.classify-btn[data-label="FORMALIZES"]{border-color:var(--formalizes); color:var(--formalizes);}
.classify-btn[data-label="WEAKLY_FORMALIZES"]{border-color:var(--weak); color:var(--weak);}
.classify-btn[data-label="NEITHER"]{border-color:var(--neither); color:var(--neither);}
.classify-btn.active[data-label="FORMALIZES"]{background:var(--formalizes); color:var(--surface);}
.classify-btn.active[data-label="WEAKLY_FORMALIZES"]{background:var(--weak); color:var(--surface);}
.classify-btn.active[data-label="NEITHER"]{background:var(--neither); color:var(--surface);}
.clearbtn{font-family:var(--mono); font-size:0.8rem; color:var(--muted); background:none; border:1px solid var(--line); border-radius:6px; padding:0.55rem 0.9rem; cursor:pointer;}
.clearbtn:hover{color:var(--ink); border-color:var(--muted);}
.notes-input{flex:1 1 160px; min-width:160px; font-family:var(--serif); font-size:0.9rem; padding:0.5rem 0.7rem; border-radius:6px; border:1px solid var(--line); background:var(--surface); color:var(--ink);}
.footerbar{display:flex; justify-content:space-between; align-items:center; margin-top:1rem; flex-wrap:wrap; gap:0.8rem;}
.key{font-family:var(--mono); background:var(--surface-2); border:1px solid var(--line); border-radius:3px; padding:0 0.35rem;}
.hint{font-family:var(--mono); font-size:0.76rem; color:var(--muted);}
</style>
</head>
<body>
<div class="wrap">
  <header>
    <div>
      <p class="eyebrow">:FORMALIZES classification</p>
      <h1>FORMALIZES, WEAKLY_FORMALIZES, or neither?</h1>
    </div>
    <div class="controls">
      <label>database
        <select id="dbFilter">
          <option value="all">all</option>
        </select>
      </label>
      <label>order
        <select id="modeFilter">
          <option value="clustered">clustered by NL (random order)</option>
          <option value="random">completely random</option>
        </select>
      </label>
      <span class="progress" id="progress">-</span>
    </div>
  </header>

  <div class="navbar">
    <button class="navbtn" id="prevBtn">&larr; Prev</button>
    <button class="navbtn" id="nextBtn">Next &rarr;</button>
    <button class="navbtn" id="unlabeledBtn">Jump to next unlabeled (U)</button>
    <span class="pos" id="posLabel"></span>
  </div>

  <div id="cardSlot"></div>

  <div class="footerbar">
    <button class="clearbtn" id="clearBtn">Clear label (0)</button>
    <span class="hint">
      <span class="key">1</span> FORMALIZES &middot;
      <span class="key">2</span> WEAKLY_FORMALIZES &middot;
      <span class="key">3</span> NEITHER &middot;
      <span class="key">0</span> clear &middot;
      <span class="key">&larr;</span>/<span class="key">&rarr;</span> prev/next &middot;
      <span class="key">U</span> next unlabeled
    </span>
  </div>
</div>

<script>
let index = 0;
let current = null;

function dbChip(db) {
  return `<span class="dbchip"><span class="dbdot" style="background:var(--db-${db}, var(--muted))"></span>${escapeHtml(db)}</span>`;
}

function escapeHtml(s) {
  return (s || '').replace(/[&<>"']/g, c => ({'&':'&amp;','<':'&lt;','>':'&gt;','"':'&quot;',"'":'&#39;'}[c]));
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

function renderCard(inst, existingLabel) {
  const title = inst.nl_title ? `<div class="nl-title">${escapeHtml(inst.nl_title)}</div>` : '';
  const notes = existingLabel ? (existingLabel.notes || '') : '';
  document.getElementById('cardSlot').innerHTML = `
    <div class="card">
      <span class="tag">NL / FL pair</span>
      ${dbChip(inst.source_database)}
      <span class="groupchip">${inst.fl_group_size} FL node(s) formalize this NL</span>
      <div class="nl-subkind">${escapeHtml(inst.nl_subkind || '')}</div>
      ${title}
      <div class="section-label">NL statement (rendered)</div>
      <div class="nl-rendered" id="nlRendered">${escapeHtml(inst.nl_content_rendered)}</div>
      <details>
        <summary>Show raw TeX</summary>
        <pre class="nl-content">${escapeHtml(inst.nl_content_raw)}</pre>
      </details>
      <div class="fl-line"><b>${escapeHtml(inst.fl_fqname || inst.fl_name || '')}</b></div>
      <div class="fl-line">${escapeHtml(inst.fl_module || '')} &middot; ${escapeHtml(inst.fl_kind || '')} &middot; ${inst.fl_dependency_count} deps</div>
      ${renderClusterSVG(inst.cluster || {fles: [], edges: []}, 'c')}
      <div class="section-label">FL declaration (raw Lean)</div>
      <pre>${escapeHtml(inst.fl_content || '')}</pre>
      <div class="classify-row">
        ${LABELS_JS.map(l => `<button class="classify-btn${existingLabel && existingLabel.label === l ? ' active' : ''}" data-label="${l}">${l}</button>`).join('')}
        <input type="text" class="notes-input" id="notesInput" placeholder="notes (optional)" value="${escapeHtml(notes)}">
      </div>
    </div>
  `;
  document.querySelectorAll('.classify-btn').forEach(btn => btn.addEventListener('click', () => classify(btn.dataset.label)));
  document.getElementById('notesInput').addEventListener('change', e => saveNotes(e.target.value));
  renderMathIn(document.getElementById('nlRendered'));
}

const LABELS_JS = ["FORMALIZES", "WEAKLY_FORMALIZES", "NEITHER"];

async function loadStats() {
  const db = document.getElementById('dbFilter').value;
  const stats = await (await fetch('/api/stats?database=' + encodeURIComponent(db))).json();
  document.getElementById('progress').innerHTML = `<b>${stats.total_labeled}</b> / ${stats.total_instances} classified &middot; ` +
    LABELS_JS.map(l => `${l}: ${stats.by_label[l] || 0}`).join(' &middot; ');
}

async function loadAt(i) {
  const db = document.getElementById('dbFilter').value;
  const mode = document.getElementById('modeFilter').value;
  const res = await fetch('/api/instance?database=' + encodeURIComponent(db) + '&mode=' + mode + '&index=' + i);
  if (!res.ok) return;
  current = await res.json();
  index = current.index;
  renderCard(current.instance, current.existing_label);
  document.getElementById('posLabel').textContent = `${index + 1} / ${current.total}`;
}

async function classify(label) {
  if (!current) return;
  const notes = document.getElementById('notesInput').value;
  await fetch('/api/label', {
    method: 'POST',
    headers: {'Content-Type': 'application/json'},
    body: JSON.stringify({ instance_id: current.instance.instance_id, label, notes }),
  });
  await loadStats();
  await jumpToNextUnlabeled();
}

async function saveNotes(notes) {
  if (!current) return;
  const existingLabel = current.existing_label ? current.existing_label.label : null;
  await fetch('/api/label', {
    method: 'POST',
    headers: {'Content-Type': 'application/json'},
    body: JSON.stringify({ instance_id: current.instance.instance_id, label: existingLabel, notes }),
  });
}

async function jumpToNextUnlabeled() {
  const db = document.getElementById('dbFilter').value;
  const mode = document.getElementById('modeFilter').value;
  const res = await (await fetch('/api/next-unlabeled?database=' + encodeURIComponent(db) + '&mode=' + mode + '&index=' + index)).json();
  await loadAt(res.index);
}

document.getElementById('prevBtn').addEventListener('click', () => loadAt(Math.max(0, index - 1)));
document.getElementById('nextBtn').addEventListener('click', () => loadAt(index + 1));
document.getElementById('unlabeledBtn').addEventListener('click', jumpToNextUnlabeled);
document.getElementById('clearBtn').addEventListener('click', () => classify(null));
document.getElementById('dbFilter').addEventListener('change', () => { index = 0; loadStats(); loadAt(0); });
document.getElementById('modeFilter').addEventListener('change', () => { index = 0; loadAt(0); });

document.addEventListener('keydown', e => {
  if (e.target.tagName === 'SELECT' || e.target.tagName === 'INPUT') return;
  if (e.key === '1') classify('FORMALIZES');
  else if (e.key === '2') classify('WEAKLY_FORMALIZES');
  else if (e.key === '3') classify('NEITHER');
  else if (e.key === '0') classify(null);
  else if (e.key === 'ArrowLeft') loadAt(Math.max(0, index - 1));
  else if (e.key === 'ArrowRight') loadAt(index + 1);
  else if (e.key.toLowerCase() === 'u') jumpToNextUnlabeled();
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
  await loadAt(0);
})();
</script>
</body>
</html>
"""


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--pairs", default=str(DEFAULT_PAIRS), help="Path to combined_pairs.json (or any get_pairs.py-style pairs file)")
    parser.add_argument("--output", default=str(DEFAULT_OUTPUT), help="Path to append classified instances (JSONL)")
    parser.add_argument(
        "--subgraphs-dir", default=str(DEFAULT_SUBGRAPHS_DIR),
        help="Directory containing <database>/subgraphs.json (export_subgraphs.py's raw output) for "
        "each database, used to recreate each instance's FORMALIZES-group/DEPENDS_ON cluster. "
        "Pass an empty string to skip loading these and hide the cluster diagram.",
    )
    parser.add_argument("--port", type=int, default=8766)
    parser.add_argument("--no-browser", action="store_true", help="Don't auto-open a browser tab")
    args = parser.parse_args()

    store = ClassificationStore(args.pairs, args.output, subgraphs_dir=args.subgraphs_dir or None)
    print(f"Loaded {len(store.by_id)} instances; {len(store.labels)} already classified in {args.output}")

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
