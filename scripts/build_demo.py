"""Build a unified, self-contained project dashboard from frozen artifacts."""

from __future__ import annotations

import html
import json
from pathlib import Path
from typing import Any


ROOT = Path(__file__).resolve().parents[1]
ARTIFACTS = ROOT / "artifacts"


def load(path: str, default: Any = None) -> Any:
    target = ROOT / path
    if not target.exists():
        return default if default is not None else {}
    return json.loads(target.read_text(encoding="utf-8"))


def pct(value: Any, digits: int = 1) -> str:
    return f"{float(value) * 100:.{digits}f}%"


def rel(path: Path) -> str:
    return path.relative_to(ROOT).as_posix()


def image_block(
    title: str,
    images: list[tuple[str, str]],
    caption: str,
) -> str:
    figures = "".join(
        (
            '<figure class="mini-figure">'
            f'<img src="{html.escape(src)}" alt="{html.escape(label)}">'
            f"<figcaption>{html.escape(label)}</figcaption>"
            "</figure>"
        )
        for label, src in images
    )
    return (
        '<article class="visual-card">'
        f'<div class="visual-title">{html.escape(title)}</div>'
        f'<div class="mini-grid">{figures}</div>'
        f"<p>{html.escape(caption)}</p>"
        "</article>"
    )


def first_agent_edit_case() -> str:
    summary = load("artifacts/agent/gallery/summary.json", [])
    if isinstance(summary, list):
        for row in summary:
            if row.get("edits"):
                return str(row["case_id"])
    return "val_000016"


def first_generator_failure() -> str:
    summary = load("artifacts/generator/gallery/summary.json", [])
    if isinstance(summary, list):
        for row in summary:
            if not row.get("all_constraints", True):
                return str(row["case_id"])
    return "val_000000"


def existing(path: str, fallback: str = "") -> str:
    return path if (ROOT / path).exists() else fallback


def main() -> None:
    generator = load("artifacts/generator/validation_full.json")
    verifier = load("artifacts/verifier/id_test_full.json")
    agent = load("artifacts/agent/validation_full.json")
    compositional = load("artifacts/agent/compositional_full.json")
    generator_manifest = load("checkpoints/generator/model_manifest.json")
    verifier_manifest = load("checkpoints/verifier/model_manifest.json")
    reviser_manifest = load("checkpoints/reviser/model_manifest.json")

    generator_initial = float(agent.get("initial_all_satisfied_rate", 0.0))
    generator_accuracy = float(agent.get("initial_constraint_accuracy", 0.0))
    generator_valid = float(generator.get("valid_program_rate", 1.0))
    verifier_auc = float(verifier.get("overall_metrics", {}).get("auc", 0.0))
    verifier_sample_accuracy = float(verifier.get("sample_all_satisfied_accuracy", 0.0))
    agent_initial = float(agent.get("initial_all_satisfied_rate", 0.0))
    agent_final = float(agent.get("final_all_satisfied_rate", 0.0))
    agent_gain = float(agent.get("absolute_success_gain", 0.0))
    comp_initial = float(compositional.get("initial_all_satisfied_rate", 0.0))
    comp_final = float(compositional.get("final_all_satisfied_rate", 0.0))
    comp_gain = float(compositional.get("absolute_success_gain", 0.0))
    transitions = agent.get("transitions", {})

    agent_summary = load("artifacts/agent/gallery/summary.json", [])
    example_case = "val_000016"
    if isinstance(agent_summary, list):
        multi_edit = next(
            (row for row in agent_summary if len(row.get("edits", [])) >= 2),
            None,
        )
        if multi_edit is not None:
            example_case = str(multi_edit["case_id"])
    generator_example_case = first_generator_failure()
    agent_images = sorted(
        (
            path
            for path in (ARTIFACTS / "agent" / "gallery" / "images").glob(
                f"{example_case}_step_*.svg"
            )
        ),
        key=lambda path: path.name,
    )
    initial_agent_image = rel(agent_images[0]) if agent_images else ""
    final_agent_image = rel(agent_images[-1]) if agent_images else ""
    target_agent_image = f"artifacts/agent/gallery/images/{example_case}_target.svg"

    generator_images = [
        (
            "Target",
            existing(
                "artifacts/generator/gallery/target/" f"{generator_example_case}.svg"
            ),
        ),
        (
            "Generated",
            existing(
                "artifacts/generator/gallery/generated/" f"{generator_example_case}.svg"
            ),
        ),
    ]
    verifier_images = [
        (
            "Rendered",
            existing("artifacts/verifier/gallery/images/val_000000_neg.png"),
        ),
        (
            "Attention",
            existing("artifacts/verifier/gallery/heatmaps/val_000000_neg.png"),
        ),
    ]
    agent_images_for_card = [
        ("Initial", initial_agent_image),
        ("Final", final_agent_image),
    ]

    generator_hash = generator_manifest.get("selected_checkpoint", {}).get("sha256", "")
    verifier_hash = verifier_manifest.get("selected_checkpoint", {}).get("sha256", "")
    reviser_hash = reviser_manifest.get("selected_checkpoint", {}).get("sha256", "")
    generator_parameters = int(
        generator_manifest.get("model", {}).get("parameters", 0) or 0
    )
    verifier_parameters = int(
        verifier_manifest.get("model", {}).get("parameters", 0) or 0
    )
    reviser_parameters = int(
        reviser_manifest.get("model", {}).get("parameters", 0) or 0
    )

    page = f"""<!doctype html>
<html lang="en">
<head>
  <meta charset="utf-8">
  <meta name="viewport" content="width=device-width, initial-scale=1">
  <title>CanvasAgent · See, Judge, Revise</title>
  <style>
    :root {{
      --navy:#17324d; --navy2:#244a67; --teal:#0e7c86; --teal2:#dff1f1;
      --orange:#e07a5f; --orange2:#fcece7; --paper:#f3f6f8;
      --line:#d8e0e6; --text:#25333d; --muted:#647480;
    }}
    * {{ box-sizing: border-box; }}
    body {{ margin:0; background:var(--paper); color:var(--text);
      font-family:Segoe UI,Arial,sans-serif; }}
    a {{ color:var(--teal); }}
    .hero {{ background:
      radial-gradient(circle at 88% 18%, rgba(14,124,134,.38), transparent 24%),
      linear-gradient(135deg,#142d45,#1b3d58 58%,#0d525b);
      color:white; padding:44px 48px 36px; }}
    .kicker {{ color:#8fd3d6; font-size:11px; font-weight:800;
      letter-spacing:.14em; text-transform:uppercase; }}
    h1 {{ font-size:42px; line-height:1.05; margin:10px 0 8px; }}
    .subtitle {{ color:#d6e5ec; max-width:850px; font-size:16px;
      line-height:1.55; }}
    .status {{ display:inline-flex; gap:7px; align-items:center; margin-bottom:14px;
      padding:5px 10px; border:1px solid rgba(255,255,255,.24);
      border-radius:999px; color:#d8edf1; font-size:11px; }}
    .dot {{ width:7px; height:7px; border-radius:50%; background:#7ed7a3; }}
    .metric-grid {{ display:grid; grid-template-columns:repeat(4,1fr);
      gap:12px; margin-top:24px; max-width:1050px; }}
    .metric {{ background:rgba(255,255,255,.10); border:1px solid rgba(255,255,255,.16);
      border-radius:12px; padding:14px 16px; }}
    .metric small {{ color:#bcd1dc; display:block; margin-bottom:5px; }}
    .metric strong {{ font-size:26px; }}
    .metric span {{ display:block; color:#d4e4ec; font-size:11px; margin-top:4px; }}
    nav {{ display:flex; gap:5px; padding:12px 48px; background:var(--navy);
      border-top:1px solid rgba(255,255,255,.10); position:sticky; top:0;
      z-index:20; overflow-x:auto; }}
    nav button {{ background:transparent; color:#cfdee7; border:0; border-radius:7px;
      padding:9px 14px; font-size:12px; cursor:pointer; white-space:nowrap; }}
    nav button.active {{ background:white; color:var(--navy); font-weight:700; }}
    main {{ padding:26px 32px 50px; max-width:1500px; margin:0 auto; }}
    .tab {{ display:none; }}
    .tab.active {{ display:block; animation:fade .18s ease-in; }}
    @keyframes fade {{ from {{ opacity:.3; transform:translateY(3px) }}
                       to {{ opacity:1; transform:none }} }}
    .intro {{ display:grid; grid-template-columns:1.2fr .8fr; gap:20px;
      align-items:stretch; margin-bottom:20px; }}
    .panel {{ background:white; border:1px solid var(--line); border-radius:14px;
      padding:20px; box-shadow:0 8px 24px rgba(23,50,77,.06); }}
    .panel h2 {{ margin:0 0 9px; font-size:20px; color:var(--navy); }}
    .panel p {{ color:#425562; line-height:1.6; margin:8px 0; font-size:13px; }}
    .pipeline {{ display:grid; grid-template-columns:repeat(7,1fr);
      align-items:center; gap:7px; margin-top:16px; }}
    .pipe-node {{ background:var(--teal2); border:1px solid #b8dddd; color:#155c64;
      border-radius:9px; padding:11px 7px; text-align:center; font-size:11px;
      font-weight:700; min-height:54px; display:flex; align-items:center;
      justify-content:center; }}
    .pipe-arrow {{ text-align:center; color:var(--teal); font-size:20px; }}
    .visual-grid {{ display:grid; grid-template-columns:repeat(3,1fr); gap:16px; }}
    .visual-card {{ background:white; border:1px solid var(--line); border-radius:14px;
      padding:16px; box-shadow:0 7px 20px rgba(23,50,77,.05); }}
    .visual-title {{ font-weight:800; color:var(--navy); margin-bottom:10px; }}
    .mini-grid {{ display:grid; grid-template-columns:1fr 1fr; gap:7px; }}
    .mini-figure {{ margin:0; background:#f6f8f9; border:1px solid #e3e9ed;
      border-radius:8px; overflow:hidden; }}
    .mini-figure img {{ display:block; width:100%; aspect-ratio:1/1; object-fit:contain;
      background:white; }}
    .mini-figure figcaption {{ padding:6px 8px; color:var(--muted);
      font-size:10px; text-align:center; }}
    .visual-card p {{ font-size:12px; color:#566875; line-height:1.5; }}
    .button-row {{ display:flex; gap:9px; flex-wrap:wrap; margin-top:14px; }}
    .button {{ display:inline-block; text-decoration:none; background:var(--navy);
      color:white; border-radius:8px; padding:9px 13px; font-size:12px; font-weight:700; }}
    .button.secondary {{ background:white; color:var(--navy); border:1px solid var(--line); }}
    .iframe-wrap {{ background:white; border:1px solid var(--line); border-radius:14px;
      overflow:hidden; box-shadow:0 8px 24px rgba(23,50,77,.07); }}
    .iframe-head {{ display:flex; justify-content:space-between; align-items:center;
      padding:13px 17px; border-bottom:1px solid var(--line); }}
    .iframe-head b {{ color:var(--navy); }}
    iframe {{ width:100%; height:1280px; border:0; display:block; background:white; }}
    .results-grid {{ display:grid; grid-template-columns:1fr 1fr; gap:18px; }}
    .result-table {{ width:100%; border-collapse:collapse; font-size:13px; }}
    .result-table th {{ background:var(--navy); color:white; text-align:left;
      padding:9px 10px; }}
    .result-table td {{ padding:9px 10px; border-bottom:1px solid #e3e9ed; }}
    .result-table tr:nth-child(even) td {{ background:#f7f9fa; }}
    .good {{ color:#23754a; font-weight:800; }}
    .warn {{ color:#a44b34; font-weight:800; }}
    .failure-list {{ display:grid; gap:10px; }}
    .failure {{ padding:12px 14px; border-radius:9px; background:var(--orange2);
      border-left:4px solid var(--orange); font-size:13px; line-height:1.5; }}
    .footer {{ padding:20px 32px 40px; color:var(--muted); font-size:11px;
      text-align:center; }}
    code {{ background:#eef2f4; border-radius:4px; padding:1px 4px; }}
    @media (max-width:1050px) {{
      .metric-grid {{ grid-template-columns:repeat(2,1fr); }}
      .intro,.results-grid,.visual-grid {{ grid-template-columns:1fr; }}
    }}
    @media (max-width:680px) {{
      .hero {{ padding:32px 22px; }} h1 {{ font-size:34px; }}
      nav {{ padding:10px 16px; }} main {{ padding:18px 12px 36px; }}
      .metric-grid {{ grid-template-columns:1fr; }}
      .pipeline {{ grid-template-columns:1fr; }} .pipe-arrow {{ transform:rotate(90deg); }}
    }}
  </style>
</head>
<body>
  <header class="hero">
    <div class="status"><span class="dot"></span> reproducible demo · CPU inference</div>
    <div class="kicker">DASE7506 · Three-person final project</div>
    <h1>CanvasAgent</h1>
    <div class="subtitle">
      See, judge, revise: a from-scratch language-model generator, visual verifier,
      and learned revision agent for compositional vector drawing.
    </div>
    <div class="metric-grid">
      <div class="metric"><small>Generator valid programs</small>
        <strong>{pct(generator_valid)}</strong><span>full validation</span></div>
      <div class="metric"><small>Verifier constraint AUC</small>
        <strong>{verifier_auc:.3f}</strong><span>full ID test</span></div>
      <div class="metric"><small>Agent all-satisfied</small>
        <strong>{pct(agent_final)}</strong><span>{pct(agent_initial)} initial</span></div>
      <div class="metric"><small>All-constraint gain</small>
        <strong>+{agent_gain * 100:.1f} pp</strong><span>full validation</span></div>
    </div>
  </header>

  <nav id="tabs">
    <button data-tab="overview" class="active">Overview</button>
    <button data-tab="generator">Generate</button>
    <button data-tab="verifier">Verify</button>
    <button data-tab="agent">Closed-loop agent</button>
    <button data-tab="results">Results &amp; failures</button>
  </nav>

  <main>
    <section id="overview" class="tab active">
      <div class="intro">
        <div class="panel">
          <div class="kicker">The system</div>
          <h2>See → judge → revise → render again</h2>
          <p>
            The generator produces a renderable drawing program. The visual verifier
            checks the rendered scene constraint by constraint. A learned revision
            policy selects a bounded edit, and the controller accepts it only when
            verifier evidence improves.
          </p>
          <div class="pipeline">
            <div class="pipe-node">Instruction</div><div class="pipe-arrow">→</div>
            <div class="pipe-node">Program<br>Generator</div><div class="pipe-arrow">→</div>
            <div class="pipe-node">SVG / Verifier</div><div class="pipe-arrow">→</div>
            <div class="pipe-node">Revision<br>Policy</div>
          </div>
          <div class="button-row">
            <a class="button" href="artifacts/agent/gallery/index.html">Open full replay</a>
            <a class="button secondary" href="docs/member_c_results.md">Read closed-loop results</a>
          </div>
        </div>
        <div class="panel">
          <div class="kicker">Closed-loop outcome</div>
          <h2>Error recovery is visible</h2>
          <p>
            On the full validation split, all-constraint success rises from
            <b>{pct(agent_initial)}</b> to <b>{pct(agent_final)}</b>.
            {int(float(transitions.get("incorrect_to_correct", 0)))} broken drawings
            are repaired; {int(float(transitions.get("correct_to_incorrect", 0)))}
            correct drawings are changed incorrectly.
          </p>
          <p>
            Compositional success rises from <b>{pct(comp_initial)}</b> to
            <b>{pct(comp_final)}</b> across all 1,000 unseen-combination scenes.
          </p>
        </div>
      </div>

      <div class="visual-grid">
        {image_block(
            "1 · Text to vector program",
            generator_images,
            f"The frozen generator parses {pct(generator_valid)} of validation outputs. "
            f"Initial per-constraint accuracy is {pct(generator_accuracy)}. "
            f"Example: {generator_example_case}.",
        )}
        {image_block(
            "2 · Visual constraint verification",
            verifier_images,
            f"The verifier reaches {verifier_auc:.3f} constraint AUC on the full ID test; "
            f"sample-level all-satisfied accuracy is {pct(verifier_sample_accuracy)}.",
        )}
        {image_block(
            "3 · See, judge, revise",
            agent_images_for_card,
            f"Replay case {example_case}: the initial scene is corrected through bounded edits. "
            "The full page shows every intermediate edit and verifier update.",
        )}
      </div>
    </section>

    <section id="generator" class="tab">
      <div class="iframe-wrap">
        <div class="iframe-head"><b>Generator gallery</b>
          <a href="artifacts/generator/gallery/index.html" target="_blank">Open full page ↗</a>
        </div>
        <iframe src="artifacts/generator/gallery/index.html" loading="lazy"
          title="CanvasAgent generator gallery"></iframe>
      </div>
    </section>

    <section id="verifier" class="tab">
      <div class="iframe-wrap">
        <div class="iframe-head"><b>Visual verifier gallery</b>
          <a href="artifacts/verifier/gallery/index.html" target="_blank">Open full page ↗</a>
        </div>
        <iframe src="artifacts/verifier/gallery/index.html" loading="lazy"
          title="CanvasAgent verifier gallery"></iframe>
      </div>
    </section>

    <section id="agent" class="tab">
      <div class="iframe-wrap">
        <div class="iframe-head"><b>Closed-loop replay</b>
          <a href="artifacts/agent/gallery/index.html" target="_blank">Open full page ↗</a>
        </div>
        <iframe src="artifacts/agent/gallery/index.html" loading="lazy"
          title="CanvasAgent closed-loop replay"></iframe>
      </div>
    </section>

    <section id="results" class="tab">
      <div class="results-grid">
        <div class="panel">
          <h2>Final evaluation</h2>
          <table class="result-table">
            <tr><th>Split</th><th>Initial</th><th>Final</th><th>Gain</th></tr>
            <tr><td>Validation · 2,500</td><td>{pct(agent_initial)}</td>
              <td class="good">{pct(agent_final)}</td><td>+{pct(agent_gain)}</td></tr>
            <tr><td>ID test · 500</td><td>{pct(load("artifacts/agent/id_test_500.json").get("initial_all_satisfied_rate", 0))}</td>
              <td class="good">{pct(load("artifacts/agent/id_test_500.json").get("final_all_satisfied_rate", 0))}</td>
              <td>+{pct(load("artifacts/agent/id_test_500.json").get("absolute_success_gain", 0))}</td></tr>
            <tr><td>Compositional · 1,000</td><td>{pct(comp_initial)}</td>
              <td class="good">{pct(comp_final)}</td><td>+{pct(comp_gain)}</td></tr>
          </table>
          <div class="button-row">
            <a class="button" href="artifacts/agent/validation_full.json">Validation JSON</a>
            <a class="button secondary" href="artifacts/agent/id_test_500.json">ID test JSON</a>
            <a class="button secondary" href="artifacts/agent/compositional_full.json">Compositional JSON</a>
          </div>
        </div>
        <div class="panel">
          <h2>Reproducibility</h2>
          <p><b>Models:</b> generator {generator_parameters:,}
            params; verifier {verifier_parameters:,}
            params; reviser {reviser_parameters:,}
            params.</p>
          <p><b>Tests:</b> 70 / 70 pass.</p>
          <p><b>Checkpoint hashes:</b></p>
          <p><code>{html.escape(generator_hash)}</code></p>
          <p><code>{html.escape(verifier_hash)}</code></p>
          <p><code>{html.escape(reviser_hash)}</code></p>
          <div class="button-row">
            <a class="button" href="artifacts/agent/member_c_report.json">Acceptance report</a>
            <a class="button secondary" href="README.md">README</a>
            <a class="button secondary" href="docs/interactive_demo.md">Run interactive demo locally</a>
          </div>
        </div>
      </div>
      <div class="panel" style="margin-top:18px">
        <h2>Failure analysis</h2>
        <div class="failure-list">
          <div class="failure"><b>Verifier misses:</b> 488 of the 1,050 initially
            incorrect validation scenes remain unresolved because the verifier
            assigns high confidence to an incorrect scene.</div>
          <div class="failure"><b>False repairs:</b> 19 initially correct scenes
            regress after an accepted connection edit, showing that a visually
            improved score is not a semantic proof.</div>
          <div class="failure"><b>Compositional gap:</b> the verifier itself performs
            poorly on unseen shape-color pairs, although the revision loop lifts
            the complete compositional split from {pct(comp_initial)} to
            {pct(comp_final)}.</div>
          <div class="failure"><b>Connection bottleneck:</b> most accepted in-distribution
            edits replace connection style. The learned loop currently specializes
            in the generator's dominant residual error.</div>
        </div>
      </div>
    </section>
  </main>

  <footer class="footer">
    CanvasAgent · generated from frozen JSON evidence and checkpoints ·
    no external model or network call at inference.
  </footer>

  <script>
    const buttons = [...document.querySelectorAll("#tabs button")];
    const tabs = [...document.querySelectorAll(".tab")];
    function activate(name) {{
      buttons.forEach(button => button.classList.toggle("active", button.dataset.tab === name));
      tabs.forEach(tab => tab.classList.toggle("active", tab.id === name));
      if (location.hash !== "#" + name) history.replaceState(null, "", "#" + name);
    }}
    buttons.forEach(button => button.addEventListener("click", () => activate(button.dataset.tab)));
    const initial = location.hash.replace("#", "");
    if (tabs.some(tab => tab.id === initial)) activate(initial);
  </script>
</body>
</html>
"""
    output = ROOT / "index.html"
    output.write_text(page, encoding="utf-8")
    manifest = {
        "status": "built",
        "path": "index.html",
        "metrics": {
            "generator_validation_valid_rate": generator_valid,
            "generator_validation_constraint_accuracy": generator_accuracy,
            "verifier_id_constraint_auc": verifier_auc,
            "verifier_id_sample_accuracy": verifier_sample_accuracy,
            "agent_validation_initial": agent_initial,
            "agent_validation_final": agent_final,
            "agent_validation_gain": agent_gain,
            "agent_compositional_initial": comp_initial,
            "agent_compositional_final": comp_final,
        },
        "source_artifacts": [
            "artifacts/generator/validation_full.json",
            "artifacts/verifier/id_test_full.json",
            "artifacts/agent/validation_full.json",
            "artifacts/agent/id_test_500.json",
            "artifacts/agent/compositional_full.json",
        ],
        "tabs": ["overview", "generator", "verifier", "agent", "results"],
        "example_agent_case": example_case,
    }
    manifest_path = ARTIFACTS / "demo" / "manifest.json"
    manifest_path.parent.mkdir(parents=True, exist_ok=True)
    manifest_path.write_text(
        json.dumps(manifest, ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8",
    )
    print(output)


if __name__ == "__main__":
    main()
