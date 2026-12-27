"""Stand-alone presentation of verified model outputs, with no JavaScript."""
from html import escape


def proportion(value):
    return "Not observed" if value is None else f"{value:.1%}"


def graph_summary(evidence):
    print("Scenario:", evidence["scenario"]["name"], "(synthetic call paths)")
    print(f'{"Policy":<21} {"Route":<22} {"Pre-fault":>12} {"Post-fault":>12} {"Recovery":>12}')
    for row in evidence["outcomes"]:
        for name, outcome in row["routes"].items():
            recovery = "none" if outcome["recovery_ticks"] is None else str(outcome["recovery_ticks"])
            print(f'{row["policy"]["name"]:<21} {name:<22} {proportion(outcome["pre_fault_success_fraction"]):>12} '
                  f'{proportion(outcome["post_fault_success_fraction"]):>12} {recovery:>12}')
    print("Required-route demo policy:", "PASS" if evidence["comparison"]["candidate_meets_required_routes"] else "FAIL")
    print("Evidence SHA-256:", evidence["report_sha256"])


def graph_dashboard(evidence):
    s = evidence["scenario"]
    rows = []
    services = []
    curves = []
    colors = ["#ff8d80", "#aab9ff", "#f2ba77", "#64e2c5", "#a6d8ff"]
    ticks = s["ticks"]
    for row, color in zip(evidence["outcomes"], colors):
        policy = escape(row["policy"]["name"])
        for name, r in row["routes"].items():
            recovery = "Not observed" if r["recovery_ticks"] is None else str(r["recovery_ticks"])
            role = "Required" if r["required"] else "Optional"
            met = ("Observed" if r["meets_required_window"] else "Not demonstrated")
            rows.append(f'<tr><td>{policy}</td><th scope="row">{escape(name)}</th><td>{role}</td>'
                        f'<td>{proportion(r["pre_fault_success_fraction"])}</td><td>{proportion(r["post_fault_success_fraction"])}</td>'
                        f'<td>{recovery}</td><td>{met}</td></tr>')
        for name, service in row["services"].items():
            held = service["dependency_held_worker_ticks"]
            work = service["worker_ticks"]
            services.append(f'<tr><td>{policy}</td><th scope="row">{escape(name)}</th><td>{held}</td>'
                            f'<td>{work}</td><td>{service["peak_waiting"]}</td></tr>')

    for route in s["routes"]:
        name = route["name"]
        path = " → ".join(escape(x) for x in route["path"])
        polylines = []
        for row, color in zip(evidence["outcomes"], colors):
            segments, points = [], []
            for point in row["routes"][name]["series"]:
                if point["success_fraction"] is None:
                    if points:
                        segments.append(points)
                    points = []
                    continue
                x = 44 + 700 * point["tick"] / max(1, ticks - 1)
                y = 220 - 180 * point["success_fraction"]
                points.append(f"{x:.1f},{y:.1f}")
            if points:
                segments.append(points)
            for segment in segments:
                if len(segment) == 1:
                    x, y = segment[0].split(",")
                    polylines.append(f'<circle cx="{x}" cy="{y}" r="1.7" fill="{color}"/>')
                else:
                    polylines.append(f'<polyline fill="none" stroke="{color}" stroke-width="2" points="{" ".join(segment)}"/>')
        fs, fe = s["fault_start"], s["fault_end"]
        start = 44 + 700 * fs / max(1, ticks - 1)
        width = 700 * (fe - fs) / max(1, ticks - 1)
        curves.append(f'<section><h2>{escape(name)}</h2><p>Call path: {path}</p><svg viewBox="0 0 784 250" role="img" '
                      f'aria-label="Per-cohort success for {escape(name)} across policies">'
                      f'<rect x="{start:.1f}" y="40" width="{width:.1f}" height="180" fill="#815d3f" opacity=".4"/>'
                      '<g stroke="#45576a"><path d="M44 40H744 M44 130H744 M44 220H744"/></g>'
                      '<g fill="#d0dae6" font-size="12"><text x="5" y="44">100%</text><text x="12" y="134">50%</text>'
                      f'<text x="19" y="224">0%</text><text x="44" y="242">0</text><text x="685" y="242">{ticks-1} ticks</text>'
                      f'</g>{"".join(polylines)}</svg></section>')

    legend = "".join(f'<span style="color:{color}">● {escape(row["policy"]["name"])}</span> '
                     for row,color in zip(evidence["outcomes"],colors))
    limitations = "".join(f'<li>{escape(x)}</li>' for x in evidence["limitations"])
    checksum = escape(evidence["report_sha256"])
    decision = "PASS" if evidence["comparison"]["candidate_meets_required_routes"] else "FAIL"
    title = escape(s["name"])
    # All scenario-derived text is escaped. No script, network fetch or external resources.
    return f'''<!DOCTYPE html><html lang="en"><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1">
<meta http-equiv="Content-Security-Policy" content="default-src 'none'; style-src 'unsafe-inline'; base-uri 'none'; form-action 'none'">
<title>{title} | SecPipeAI graph lab</title>
<style>body{{background:#101923;color:#edf4fa;font:16px/1.5 system-ui;margin:0}}main{{max-width:1100px;padding:24px;margin:auto}}section{{padding:20px;background:#192737;border:1px solid #344859;border-radius:12px;margin:16px 0;overflow:auto}}th,td{{padding:10px;text-align:left;white-space:nowrap;border-bottom:1px solid #344859}}table{{width:100%;border-collapse:collapse}}svg{{width:100%;min-width:440px}}code{{overflow-wrap:anywhere}}small{{color:#9fc0e3;letter-spacing:.08em}}</style>
<main><small>SECPIPEAI / MULTI-SERVICE ASSURANCE LAB / OFFLINE</small><h1>{title}</h1>
<p>Required-route demonstration: <b>{decision}</b>. Synthetic model evidence, not a compliance determination.</p>
<section><h2>Per-route observations</h2><table><thead><tr><th>Policy</th><th>Route</th><th>Scope</th><th>Pre-fault</th><th>Post-fault</th><th>Recovery ticks</th><th>Window criterion</th></tr></thead><tbody>{"".join(rows)}</tbody></table></section>
<p>{legend}</p><p>Shading marks the configured slowdown; gaps indicate no arrivals, not success.</p>
{"".join(curves)}
<section><h2>Shared worker occupancy</h2><table><thead><tr><th>Policy</th><th>Service</th><th>Dependency-held worker-ticks</th><th>Total worker-ticks</th><th>Peak queue</th></tr></thead><tbody>{"".join(services)}</tbody></table></section>
<section><h2>Limits and evidence</h2><ul>{limitations}</ul><p>Report SHA-256: <code>{checksum}</code></p></section></main></html>'''
