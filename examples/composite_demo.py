"""0.3.0 composite tour: CSCV/PBO + stability heatmap + HTML + events."""
import json
import random
from pathlib import Path

from quant_overfit_audit import (EventBus, build_audit_report, cscv_pbo,
                                 event_from_cscv, event_from_heatmap,
                                 events_from_findings,
                                 parameter_stability_heatmap,
                                 render_audit_html, run_checks,
                                 synthetic_returns)


def main() -> None:
    rng = random.Random(42)
    # 16 candidate configurations x 320 periods; config 0 has a small edge,
    # the rest are noise -- exactly what PBO is meant to adjudicate.
    matrix = [[rng.gauss(0.003 if j == 0 else 0.0, 0.01)
               for _ in range(320)] for j in range(16)]
    cscv = cscv_pbo(matrix, n_blocks=16)
    print("CSCV:", json.dumps({k: v for k, v in cscv.to_dict().items()
                               if k != "logits"}, indent=2))

    heatmap = parameter_stability_heatmap(
        "fast", [2, 3, 5, 8, 13], "slow", [10, 20, 30, 50],
        lambda p: 1.0 - abs(p["fast"] - 5) * 0.04 - abs(p["slow"] - 20) * 0.004)
    print(heatmap.to_ascii())
    print("neighbour stability:", round(heatmap.neighbour_stability(), 3),
          "plateau:", f"{heatmap.plateau_fraction():.0%}")

    returns = synthetic_returns(300, seed=4)
    findings = run_checks(returns)
    bus = EventBus()
    bus.publish_many(events_from_findings(findings, "demo"))
    bus.publish(event_from_cscv(cscv, "demo"))
    bus.publish(event_from_heatmap(heatmap, "demo"))
    print("events:", len(bus), bus.counts())

    out = Path("audit-report.html")
    out.write_text(render_audit_html(build_audit_report(returns), returns,
                                     findings=findings, cscv=cscv,
                                     heatmap=heatmap), encoding="utf-8")
    print("wrote", out, out.stat().st_size, "bytes")


if __name__ == "__main__":
    main()
