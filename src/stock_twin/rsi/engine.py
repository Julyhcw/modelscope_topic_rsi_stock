"""Controlled RSI evolution engine with validation gating and rollback."""

from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor, as_completed
from typing import Any

import pandas as pd

from stock_twin.agent.baseline_agent import AgentMode, run_expert_agent
from stock_twin.eval.portfolio import compute_portfolio_metrics
from stock_twin.eval.verifier import verify_prediction
from stock_twin.pit.gateway import PointInTimeGateway
from stock_twin.rsi.attribution import propose_rsi_update
from stock_twin.rsi.store import RSISnapshot, RSIStore


def summarize_records(records: list[dict[str, Any]]) -> dict[str, Any]:
    valid = [r for r in records if "prediction" in r]
    total = len(records)
    if not valid:
        return {
            "valid": 0,
            "total": total,
            "excess_acc": 0.0,
            "ic": 0.0,
            "rank_ic": 0.0,
            "zero_leak_rate": 0.0,
            "avg_proc_score": 0.0,
            "total_tokens": 0,
            "avg_tokens": 0.0,
            "avg_latency_s": 0.0,
        }
    acc = sum(r["correct"] for r in valid) / len(valid)
    zero_leak = sum(r["verification"]["zero_leakage"] for r in valid) / len(valid)
    avg_proc = sum(r["verification"]["process_score"] for r in valid) / len(valid)
    df = pd.DataFrame(valid)
    if df["signed_score"].nunique() > 1 and df["excess_ret"].nunique() > 1:
        ic = float(df["signed_score"].corr(df["excess_ret"], method="pearson"))
        rank_ic = float(df["signed_score"].rank().corr(df["excess_ret"].rank(), method="pearson"))
    else:
        ic = 0.0
        rank_ic = 0.0
    tot_tok = sum((r.get("prompt_tokens") or 0) + (r.get("completion_tokens") or 0) for r in valid)
    avg_lat = sum(r.get("latency_s", 0.0) for r in valid) / len(valid)
    return {
        "valid": len(valid),
        "total": total,
        "excess_acc": round(acc, 4),
        "ic": round(ic, 4),
        "rank_ic": round(rank_ic, 4),
        "zero_leak_rate": round(zero_leak, 4),
        "avg_proc_score": round(avg_proc, 4),
        "total_tokens": tot_tok,
        "avg_tokens": round(tot_tok / len(valid), 1),
        "avg_latency_s": round(avg_lat, 2),
    }


def _eval_one(
    default_symbol: str,
    sample: dict[str, Any],
    snapshot: RSISnapshot | None,
    mode: AgentMode,
) -> dict[str, Any]:
    sym = sample.get("symbol", default_symbol)
    gw = PointInTimeGateway(as_of_date=sample["as_of_date"])
    try:
        out = run_expert_agent(sym, gw, snapshot=snapshot, mode=mode)
        pred = out["prediction"]
        ver = verify_prediction(pred, gw).to_dict()
        signed = pred["confidence"] if pred["direction"] == "UP" else -pred["confidence"]
        return {
            **sample,
            "symbol": sym,
            "prediction": pred,
            "signed_score": signed,
            "correct": pred["direction"] == sample["excess_label"],
            "verification": ver,
            "prompt_tokens": out["prompt_tokens"],
            "completion_tokens": out["completion_tokens"],
            "latency_s": out["latency_s"],
        }
    except Exception as e:
        return {**sample, "symbol": sym, "error": f"{type(e).__name__}: {e}"[:200]}


def evaluate_window(
    symbol: str,
    samples: list[dict[str, Any]],
    snapshot: RSISnapshot | None = None,
    mode: AgentMode = "full_rsi",
    max_workers: int = 2,
    use_portfolio_metrics: bool = False,
) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    records: list[dict[str, Any]] = []
    if max_workers <= 1 or len(samples) <= 1:
        for s in samples:
            records.append(_eval_one(symbol, s, snapshot, mode))
    else:
        with ThreadPoolExecutor(max_workers=max_workers) as pool:
            futs = [pool.submit(_eval_one, symbol, s, snapshot, mode) for s in samples]
            for fut in as_completed(futs):
                records.append(fut.result())
        records.sort(key=lambda r: (r["as_of_date"], r.get("symbol", "")))

    metrics = compute_portfolio_metrics(records) if use_portfolio_metrics else summarize_records(records)
    return records, metrics


def accepts_candidate(
    base: dict[str, Any],
    cand: dict[str, Any],
    max_token_overhead: float = 1.35,
    min_valid_ratio: float = 0.85,
    max_rank_ic_drop: float = 0.05,
) -> tuple[bool, str]:
    """Joint deterministic validation gate: accuracy + RankIC + coverage + token budget."""
    if cand["valid"] == 0 or cand["total"] == 0:
        return False, "candidate produced 0 valid predictions"
    if (cand["valid"] / cand["total"]) < min_valid_ratio:
        return False, f"valid coverage too low ({cand['valid']}/{cand['total']} < {min_valid_ratio:.0%})"
    if cand["zero_leak_rate"] < 1.0:
        return False, f"leakage detected (zero_leak_rate={cand['zero_leak_rate']})"
    if base["avg_tokens"] > 0 and cand["avg_tokens"] > base["avg_tokens"] * max_token_overhead:
        return False, f"token budget exceeded ({cand['avg_tokens']} > {base['avg_tokens'] * max_token_overhead:.1f})"

    acc_gain = cand["excess_acc"] - base["excess_acc"]
    ic_gain = cand["rank_ic"] - base["rank_ic"]

    if acc_gain > 1e-6:
        if ic_gain < -max_rank_ic_drop:
            return False, (
                f"acc improved ({base['excess_acc']:.1%} -> {cand['excess_acc']:.1%}) "
                f"but rank_ic degraded ({base['rank_ic']:+.3f} -> {cand['rank_ic']:+.3f})"
            )
        return True, f"excess_acc improved {base['excess_acc']:.1%} -> {cand['excess_acc']:.1%} (rank_ic {base['rank_ic']:+.3f} -> {cand['rank_ic']:+.3f})"

    if abs(acc_gain) <= 1e-6 and ic_gain > 0.05:
        return True, f"excess_acc tied ({cand['excess_acc']:.1%}) and rank_ic improved {base['rank_ic']:+.3f} -> {cand['rank_ic']:+.3f}"

    return False, (
        f"no sufficient gain (acc {base['excess_acc']:.1%} -> {cand['excess_acc']:.1%}, "
        f"rank_ic {base['rank_ic']:+.3f} -> {cand['rank_ic']:+.3f})"
    )


def run_rsi_evolution(
    symbol: str,
    train_samples: list[dict[str, Any]],
    val_samples: list[dict[str, Any]],
    store: RSIStore,
    rounds: int = 3,
) -> list[dict[str, Any]]:
    """Run controlled multi-round RSI with validation gating and rollback."""
    active = store.init_base()
    print(f"[RSI] Evaluating base {active.version} on validation window ({len(val_samples)} samples)...")
    _, best_val_metrics = evaluate_window(symbol, val_samples, snapshot=active, mode="full_rsi")
    print(f"[RSI] Base {active.version} val: {best_val_metrics}")

    history: list[dict[str, Any]] = []
    for r in range(1, rounds + 1):
        print(f"\n=== RSI Round {r}/{rounds} (parent={active.version}) ===")
        train_recs, train_metrics = evaluate_window(symbol, train_samples, snapshot=active, mode="full_rsi")
        print(f"  Train metrics: {train_metrics}")

        bundle = propose_rsi_update(round_id=r, parent=active, train_records=train_recs)
        print(
            f"  Proposed: +{len(bundle.new_memories)} mem, +{len(bundle.new_skills)} skill, "
            f"-{len(bundle.retire_rule_ids)} retire | {bundle.summary}"
        )

        if not bundle.new_memories and not bundle.new_skills and not bundle.retire_rule_ids:
            cand = store.save_candidate(active, r, [], [], [], diff_summary="no-op (noise only)")
            committed = store.commit_decision(cand, "ROLLED_BACK", best_val_metrics)
            history.append({"round": r, "decision": "ROLLED_BACK", "reason": "no-op", "val_metrics": best_val_metrics})
            print(f"  Decision: ROLLED_BACK (no-op) -> active remains {active.version}")
            continue

        cand = store.save_candidate(
            parent=active,
            round_id=r,
            new_memories=bundle.new_memories,
            new_skills=bundle.new_skills,
            retire_rule_ids=bundle.retire_rule_ids,
            diff_summary=bundle.summary,
        )
        _, cand_val_metrics = evaluate_window(symbol, val_samples, snapshot=cand, mode="full_rsi")
        ok, reason = accepts_candidate(best_val_metrics, cand_val_metrics)
        decision = "ACCEPTED" if ok else "ROLLED_BACK"
        committed = store.commit_decision(cand, decision, cand_val_metrics)
        if ok:
            active = committed
            best_val_metrics = cand_val_metrics
        history.append({
            "round": r,
            "version": committed.version,
            "decision": decision,
            "reason": reason,
            "train_metrics": train_metrics,
            "val_metrics": cand_val_metrics,
            "proposal": bundle.model_dump(),
        })
        print(f"  Val metrics: {cand_val_metrics}")
        print(f"  Decision: {decision} ({reason}) -> active={active.version}")

    return history
