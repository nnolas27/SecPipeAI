"""Command line interface for reproducible offline resilience assessments."""
import argparse
import html
import json
from pathlib import Path
import sys

from .engine import Scenario, report, verify
from .sweep import sweep
from .graph import GRAPH_ENGINE, GraphScenario, graph_report, verify_graph
from .graph_view import graph_dashboard, graph_summary
from .graph_study import STUDY_ENGINE, graph_study, verify_graph_study
from .testbed import measure, check_measurement
from .calibration import calibration_report, verify_calibration

def read_json(path):
    # Bound pre-parse file size, not just the JSON scenario.
    with open(path, "rb") as f:
        data = f.read(10_000_001)
    if len(data) > 10_000_000:
        raise ValueError("JSON input exceeds 10 MB")
    return json.loads(data)

def summary(evidence):
    print(f'Scenario: {evidence["scenario"]["name"]} (synthetic)')
    print(f'{"Policy":<21} {"Post-fault":>10} {"Recovery":>10} {"Attempts":>10} {"Peak queue":>10}')
    for row in evidence["outcomes"]:
        recover = "none" if row["recovery_ticks"] is None else str(row["recovery_ticks"])
        print(f'{row["policy"]["name"]:<21} {row["post_fault_success_fraction"]:>9.1%} {recover:>10} {row["attempts"]:>10} {row["peak_waiting"]:>10}')
    print("Demo policy:", "PASS" if evidence["comparison"]["candidate_meets_demo_policy"] else "FAIL")
    print("Evidence SHA-256:", evidence["report_sha256"])

def dashboard(evidence):
    e = html.escape
    title = e(evidence["scenario"]["name"])
    rows = []
    curves = []
    colors = ["#c94c43", "#b17be9", "#f2b862", "#53e6bd", "#7aafff"]
    ticks = evidence["scenario"]["ticks"]
    for row, color in zip(evidence["outcomes"], colors):
        name = e(row["policy"]["name"])
        recover = "Not observed" if row["recovery_ticks"] is None else str(row["recovery_ticks"])+" ticks"
        rows.append(f'<tr><th scope="row"><span style="color:{color}">●</span> {name}</th><td>{row["post_fault_success_fraction"]:.1%}</td><td>{recover}</td><td>{row["attempts"]}</td><td>{row["peak_waiting"]}</td></tr>')
        points = " ".join(f'{40+700*r["tick"]/max(1,ticks-1):.1f},{220-180*r["success_fraction"]:.1f}' for r in row["series"])
        curves.append(f'<polyline fill="none" stroke="{color}" stroke-width="2" stroke-linejoin="round" points="{points}"/>')
    fs, fe = evidence["scenario"]["fault_start"], evidence["scenario"]["fault_end"]
    x = 40 + 700*fs/max(1,ticks-1)
    width = 700*(fe-fs)/max(1,ticks-1)
    checksum=e(evidence["report_sha256"])
    decision="PASS" if evidence["comparison"]["candidate_meets_demo_policy"] else "FAIL"
    refs="".join(f'<li><b>{e(c["catalog"])} {e(c["control"])}</b> — {e(c["evidence"])}</li>' for c in evidence["control_references"])
    limitations="".join(f'<li>{e(x)}</li>' for x in evidence["limitations"])
    return f'''<!DOCTYPE html>
<html lang="en"><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1"><meta http-equiv="Content-Security-Policy" content="default-src 'none'; style-src 'unsafe-inline'; img-src 'none'; base-uri 'none'; form-action 'none'"><title>{title} | SecPipeAI Resilience Lab</title>
<style>body{{margin:0;background:#101923;color:#e8eef5;font:16px system-ui;line-height:1.55}}main{{max-width:1000px;padding:32px;margin:auto}}h1{{font-size:clamp(28px,5vw,48px);line-height:1.1}}small{{letter-spacing:.1em;color:#8eafd3}}section{{background:#192737;border:1px solid #324358;border-radius:16px;padding:22px;margin:18px 0;overflow:auto}}table{{width:100%;border-collapse:collapse;text-align:left}}th,td{{padding:12px 8px;border-bottom:1px solid #324358;white-space:nowrap}}code{{overflow-wrap:anywhere}}svg{{width:100%;min-width:450px}}.badge{{display:inline-block;background:#314f59;border-radius:8px;padding:5px 10px}}li{{margin:8px 0}}</style>
<main><small>SECPIPEAI / RESILIENCE LAB / OFFLINE EXPERIMENT</small><h1>{title}</h1><p>Compare recovery policies on a modeled worker pool. <b>Synthetic evidence only.</b></p><p class="badge">Demo policy: {decision}</p>
<section><h2>Policy comparison</h2><table><thead><tr><th>Policy</th><th>Post-fault success</th><th>Recovery</th><th>Attempts</th><th>Peak queue</th></tr></thead><tbody>{"".join(rows)}</tbody></table>
<h2>Success by arrival cohort</h2><svg viewBox="0 0 780 250" role="img" aria-label="Success over time. Shaded area marks the modeled slowdown; colors match the table."><rect x="{x:.1f}" y="40" width="{width:.1f}" height="180" fill="#835136" opacity=".35"/><g stroke="#40566d"><path d="M40 40H740 M40 130H740 M40 220H740"/></g><g fill="#c3d2e3" font-size="12"><text x="4" y="44">100%</text><text x="9" y="134">50%</text><text x="16" y="224">0%</text><text x="40" y="242">0</text><text x="690" y="242">{ticks-1} ticks</text></g>{"".join(curves)}</svg></section>
<section><h2>Control evidence references</h2><ul>{refs}</ul><p>None of these references is a compliance determination.</p></section>
<section><h2>Reproducibility and limits</h2><p>Evidence SHA-256: <code>{checksum}</code></p><ul>{limitations}</ul></section></main></html>'''

def main(argv=None):
    parser=argparse.ArgumentParser(description=__doc__)
    commands=parser.add_subparsers(dest="command",required=True)
    run=commands.add_parser("run",help="Compare policies against a bounded synthetic scenario")
    run.add_argument("scenario")
    run.add_argument("--json",dest="json_path")
    run.add_argument("--html",dest="html_path")
    run.add_argument("--gate",action="store_true",help="Exit 1 when demo candidate fails the scenario threshold")
    graph_run=commands.add_parser("graph-run", help="Compare policies across a synthetic shared call graph")
    graph_run.add_argument("scenario")
    graph_run.add_argument("--json",dest="json_path")
    graph_run.add_argument("--html",dest="html_path")
    graph_run.add_argument("--gate", action="store_true",help="Require every designated route to meet its window")
    graph_grid=commands.add_parser("graph-study",help="Evaluate a bounded capacity/load grid and reverse-order sensitivity")
    graph_grid.add_argument("scenario")
    graph_grid.add_argument("--service",required=True)
    graph_grid.add_argument("--route",required=True)
    graph_grid.add_argument("--workers",type=int,nargs="+",required=True)
    graph_grid.add_argument("--rates",type=int,nargs="+",required=True)
    graph_grid.add_argument("--reverse-routes",action="store_true")
    graph_grid.add_argument("--json",dest="json_path",required=True)
    study=commands.add_parser("sweep",help="Explore queue, timeout, and retry sensitivity")
    study.add_argument("scenario")
    study.add_argument("--queues",type=int,nargs="+",required=True)
    study.add_argument("--timeouts",type=int,nargs="+",required=True)
    study.add_argument("--retries",type=int,nargs="+",required=True)
    study.add_argument("--json",dest="json_path",required=True)
    testbed=commands.add_parser("testbed",help="Measure a controlled local worker-pool isolation experiment (no network)")
    testbed.add_argument("--trials",type=int,default=8)
    testbed.add_argument("--observe-ms",type=int,default=100)
    testbed.add_argument("--json",dest="json_path",required=True)
    calibration=commands.add_parser("calibrate-local",help="Measure and compare held-out local worker traces")
    calibration.add_argument("--json",dest="json_path",required=True)
    check_calibration=commands.add_parser("check-calibration",help="Recompute predictions from saved trace evidence, not wall-clock measurements")
    check_calibration.add_argument("report")
    check_local=commands.add_parser("check-measurement",help="Check local measurement integrity and internal consistency, not authenticity")
    check_local.add_argument("report")
    check=commands.add_parser("verify",help="Recompute and verify a saved JSON report offline")
    check.add_argument("report")
    args=parser.parse_args(argv)
    try:
        if args.command=="calibrate-local":
            result=calibration_report()
            Path(args.json_path).write_text(json.dumps(result,sort_keys=True,indent=2,allow_nan=False)+"\n",encoding="utf-8")
            print(json.dumps(result["summary"],sort_keys=True))
            print("Evidence SHA-256:",result["evidence_sha256"])
            return 0
        if args.command=="check-calibration":
            valid=verify_calibration(read_json(args.report))
            print("Trace-derived predictions verified; measurements not independently authenticated" if valid else "Calibration evidence failed")
            return 0 if valid else 1
        if args.command=="testbed":
            result=measure(args.trials,args.observe_ms)
            Path(args.json_path).write_text(json.dumps(result,sort_keys=True,indent=2,allow_nan=False)+"\n",encoding="utf-8")
            print(json.dumps(result["summary"],sort_keys=True))
            print("Measurement SHA-256:",result["measurement_sha256"])
            return 0
        if args.command=="check-measurement":
            valid=check_measurement(read_json(args.report))
            print("Measurement internally consistent; authenticity not established" if valid else "Measurement failed integrity or consistency check")
            return 0 if valid else 1
        if args.command=="verify":
            obj=read_json(args.report)
            engine=obj.get("engine") if isinstance(obj,dict) else None
            valid=(verify_graph(obj) if engine==GRAPH_ENGINE else
                   verify_graph_study(obj) if engine==STUDY_ENGINE else verify(obj))
            print("Verified reproducible evidence" if valid else "Evidence failed verification")
            return 0 if valid else 1
        if args.command=="graph-study":
            if Path(args.scenario).resolve()==Path(args.json_path).resolve():
                raise ValueError("output must not overwrite scenario")
            result=graph_study(GraphScenario.read(read_json(args.scenario)),args.service,args.route,args.workers,args.rates,args.reverse_routes)
            Path(args.json_path).write_text(json.dumps(result,sort_keys=True,indent=2,allow_nan=False)+"\n",encoding="utf-8")
            print(json.dumps(result["summary"],sort_keys=True))
            print("Study SHA-256:",result["study_sha256"])
            return 0
        if args.command=="sweep":
            if Path(args.scenario).resolve()==Path(args.json_path).resolve():
                raise ValueError("output must not overwrite scenario")
            result=sweep(Scenario.read(read_json(args.scenario)),queue_limits=args.queues,timeouts=args.timeouts,retries=args.retries)
            Path(args.json_path).write_text(json.dumps(result,sort_keys=True,indent=2,allow_nan=False)+"\n",encoding="utf-8")
            print(json.dumps(result["summary"],sort_keys=True))
            print("Study SHA-256:",result["study_sha256"])
            return 0
        targets=[Path(x).resolve() for x in (args.json_path,args.html_path) if x]
        if len(set(targets)) != len(targets) or Path(args.scenario).resolve() in targets:
            raise ValueError("output paths must be distinct from each other and from the scenario")
        if args.command=="graph-run":
            evidence=graph_report(GraphScenario.read(read_json(args.scenario)))
            # Compact bounded artifact so the offline verifier can consume it.
            encoded=json.dumps(evidence,sort_keys=True,separators=(",",":"),allow_nan=False)+"\n"
            if len(encoded.encode("utf-8"))>10_000_000:
                raise ValueError("graph evidence exceeds 10 MB verifier input bound")
            if args.json_path:
                Path(args.json_path).write_text(encoded,encoding="utf-8")
            if args.html_path:
                Path(args.html_path).write_text(graph_dashboard(evidence),encoding="utf-8")
            graph_summary(evidence)
            return int(args.gate and not evidence["comparison"]["candidate_meets_required_routes"])
        evidence=report(Scenario.read(read_json(args.scenario)))
        if args.json_path:
            Path(args.json_path).write_text(json.dumps(evidence,sort_keys=True,indent=2,allow_nan=False)+"\n",encoding="utf-8")
        if args.html_path:
            Path(args.html_path).write_text(dashboard(evidence),encoding="utf-8")
        summary(evidence)
        return int(args.gate and not evidence["comparison"]["candidate_meets_demo_policy"])
    except (OSError,ValueError,TypeError,KeyError,RecursionError,RuntimeError) as exc:
        print(f"resilience_lab: {exc}",file=sys.stderr)
        return 2

if __name__ == "__main__":
    sys.exit(main())
