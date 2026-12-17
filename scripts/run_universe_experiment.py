"""Multi-stock cross-sectional RSI + Portfolio experiment across the 9-stock universe.

Includes:
  - Non-LLM quantitative baselines (momentum & reversal) behind PointInTimeGateway
  - Controlled multi-round RSI with noise-aware attribution & validation gating
  - Cross-sectional RankIC, Top-3 portfolio Sharpe & Max Drawdown
  - Frozen held-out ablation (baseline, single_reflect, memory_only, full_rsi)
  - Per-stage JSON caching under runs/rsi_universe/cache/ for safe resumption
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from stock_twin.eval.ground_truth import build_ground_truth
from stock_twin.eval.portfolio import compute_portfolio_metrics, run_quant_baseline
from stock_twin.rsi.attribution import propose_rsi_update
from stock_twin.rsi.engine import accepts_candidate, evaluate_window
from stock_twin.rsi.store import RSIStore
from stock_twin.universe import DEFAULT_UNIVERSE


def _load_or_eval(
    cache_dir: Path,
    cache_name: str,
    samples: list[dict],
    snapshot,
    mode: str,
    max_workers: int = 2,
) -> tuple[list[dict], dict]:
    cache_dir.mkdir(parents=True, exist_ok=True)
    path = cache_dir / f"{cache_name}.json"
    if path.exists():
        recs = json.loads(path.read_text(encoding="utf-8"))
        m = compute_portfolio_metrics(recs, top_k=3)
        if m["total"] > 0 and (m["valid"] / m["total"]) >= 0.8:
            return recs, m
        print(f"  [cache-invalidate] {cache_name}: valid={m['valid']}/{m['total']}, re-running...", flush=True)
    recs, metrics = evaluate_window(
        symbol="MULTI",
        samples=samples,
        snapshot=snapshot,
        mode=mode,  # type: ignore[arg-type]
        max_workers=max_workers,
        use_portfolio_metrics=True,
    )
    path.write_text(json.dumps(recs, ensure_ascii=False, indent=2), encoding="utf-8")
    return recs, metrics


def _build_universe_samples(start_date: str = "2026-04-01", horizon: int = 20, step: int = 12) -> list[dict]:
    all_samples: list[dict] = []
    for meta in DEFAULT_UNIVERSE:
        for s in build_ground_truth(meta.symbol, start_date=start_date, horizon=horizon, step=step):
            all_samples.append({**s, "symbol": meta.symbol, "name": meta.name, "sector": meta.sector})
    all_samples.sort(key=lambda r: (r["as_of_date"], r["symbol"]))
    return all_samples


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--run-dir", default="runs/rsi_universe", help="Output directory")
    p.add_argument("--workers", type=int, default=2, help="Concurrent LLM workers")
    p.add_argument("--rounds", type=int, default=2, help="Number of RSI rounds")
    args = p.parse_args()

    run_dir = Path(args.run_dir)
    cache_dir = run_dir / "cache"
    workers = args.workers

    all_samples = _build_universe_samples(start_date="2026-04-01", horizon=20, step=12)
    train_samples = [s for s in all_samples if s["as_of_date"] < "2026-08-01"]
    val_samples = [s for s in all_samples if "2026-08-01" <= s["as_of_date"] < "2026-09-21"]
    held_out = [s for s in all_samples if s["as_of_date"] >= "2026-09-21"]

    print(
        f"Universe split (9 stocks, run_dir={run_dir}, workers={workers}): "
        f"W(train)={len(train_samples)} ({len({s['as_of_date'] for s in train_samples})} dates), "
        f"V(val)={len(val_samples)} ({len({s['as_of_date'] for s in val_samples})} dates), "
        f"Held-out={len(held_out)} ({len({s['as_of_date'] for s in held_out})} dates)"
    )

    store = RSIStore(run_dir / "store")
    active = store.init_base()
    _, best_val = _load_or_eval(cache_dir, "val_v0", val_samples, active, "full_rsi", max_workers=workers)
    print(f"[Base v0] Val: {best_val}", flush=True)

    evo_history: list[dict] = []
    for r in range(1, args.rounds + 1):
        print(f"\n=== Universe RSI Round {r}/{args.rounds} (parent={active.version}) ===", flush=True)
        train_recs, train_m = _load_or_eval(
            cache_dir, f"train_r{r}_{active.version}", train_samples, active, "full_rsi", max_workers=workers
        )
        print(f"  Train: {train_m}", flush=True)

        bundle = propose_rsi_update(round_id=r, parent=active, train_records=train_recs)
        print(
            f"  Proposed: +{len(bundle.new_memories)} mem, +{len(bundle.new_skills)} skill, "
            f"-{len(bundle.retire_rule_ids)} retire | {bundle.summary}",
            flush=True,
        )

        if not bundle.new_memories and not bundle.new_skills and not bundle.retire_rule_ids:
            cand = store.save_candidate(active, r, [], [], [], diff_summary="no-op")
            store.commit_decision(cand, "ROLLED_BACK", best_val)
            evo_history.append({"round": r, "decision": "ROLLED_BACK", "reason": "no-op", "val_metrics": best_val})
            continue

        cand = store.save_candidate(
            parent=active,
            round_id=r,
            new_memories=bundle.new_memories,
            new_skills=bundle.new_skills,
            retire_rule_ids=bundle.retire_rule_ids,
            diff_summary=bundle.summary,
        )
        _, cand_val = _load_or_eval(cache_dir, f"val_r{r}_cand", val_samples, cand, "full_rsi", max_workers=workers)
        gate_base = {**best_val, "rank_ic": best_val["mean_cs_rank_ic"]}
        gate_cand = {**cand_val, "rank_ic": cand_val["mean_cs_rank_ic"]}
        ok, reason = accepts_candidate(gate_base, gate_cand)
        decision = "ACCEPTED" if ok else "ROLLED_BACK"
        committed = store.commit_decision(cand, decision, cand_val)
        if ok:
            active = committed
            best_val = cand_val
        evo_history.append({
            "round": r,
            "version": committed.version,
            "decision": decision,
            "reason": reason,
            "train_metrics": train_m,
            "val_metrics": cand_val,
            "proposal": bundle.model_dump(),
        })
        print(f"  Val: {cand_val}", flush=True)
        print(f"  Decision: {decision} ({reason}) -> active={active.version}", flush=True)

    print(f"\n=== Held-Out Frozen Evaluation (active={active.version}, samples={len(held_out)}) ===", flush=True)
    held_out_summary: dict[str, dict] = {}
    for qkind in ("momentum", "reversal"):
        q_recs = run_quant_baseline(held_out, kind=qkind)
        q_m = compute_portfolio_metrics(q_recs, top_k=3)
        held_out_summary[f"quant_{qkind}"] = q_m
        print(f"  [quant_{qkind:<9}] {q_m}", flush=True)

    for mode in ("baseline", "single_reflect", "memory_only", "full_rsi"):
        _, m = _load_or_eval(cache_dir, f"heldout_{mode}_{active.version}", held_out, active, mode, max_workers=workers)
        held_out_summary[mode] = m
        print(f"  [{mode:<15}] {m}", flush=True)

    run_dir.mkdir(parents=True, exist_ok=True)
    (run_dir / "report.json").write_text(
        json.dumps(
            {
                "universe_size": len(DEFAULT_UNIVERSE),
                "split": {"train": len(train_samples), "val": len(val_samples), "held_out": len(held_out)},
                "active_version": active.version,
                "active_snapshot": active.model_dump(),
                "evolution_history": evo_history,
                "held_out_summary": held_out_summary,
            },
            ensure_ascii=False,
            indent=2,
        ),
        encoding="utf-8",
    )
    print(f"\nSaved universe report -> {run_dir / 'report.json'}")


if __name__ == "__main__":
    main()
