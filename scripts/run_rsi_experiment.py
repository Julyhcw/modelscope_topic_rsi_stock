"""Run controlled RSI evolution + held-out ablation experiment for 300750."""

from __future__ import annotations

import json
from pathlib import Path

from stock_twin.eval.ground_truth import build_ground_truth
from stock_twin.rsi.engine import evaluate_window, run_rsi_evolution
from stock_twin.rsi.store import RSIStore

RUN_DIR = Path("runs/rsi_300750")


def main() -> None:
    symbol = "300750"
    all_samples = build_ground_truth(symbol, start_date="2026-04-01", horizon=20, step=7)

    # Strict chronological split:
    #   W (evolution): 2026-04-01 .. 2026-07-31
    #   V (validation gate): 2026-08-01 .. 2026-09-20
    #   Held-out (frozen evaluation): >= 2026-09-21
    train_samples = [s for s in all_samples if s["as_of_date"] < "2026-08-01"]
    val_samples = [s for s in all_samples if "2026-08-01" <= s["as_of_date"] < "2026-09-21"]
    held_out_samples = [s for s in all_samples if s["as_of_date"] >= "2026-09-21"]

    print(
        f"Chronological split for {symbol}: "
        f"W(train)={len(train_samples)}, V(val)={len(val_samples)}, Held-out={len(held_out_samples)}"
    )

    store = RSIStore(RUN_DIR / "store")
    evo_history = run_rsi_evolution(
        symbol=symbol,
        train_samples=train_samples,
        val_samples=val_samples,
        store=store,
        rounds=2,
    )

    active = store.get_active()
    print(f"\n=== Held-Out Frozen Evaluation (active={active.version}, samples={len(held_out_samples)}) ===")
    ablation_summary: dict[str, dict] = {}
    ablation_details: dict[str, list] = {}
    for mode in ("baseline", "single_reflect", "memory_only", "full_rsi"):
        recs, metrics = evaluate_window(symbol, held_out_samples, snapshot=active, mode=mode)
        ablation_summary[mode] = metrics
        ablation_details[mode] = recs
        print(f"  [{mode:<14}] {metrics}")

    RUN_DIR.mkdir(parents=True, exist_ok=True)
    (RUN_DIR / "report.json").write_text(
        json.dumps(
            {
                "symbol": symbol,
                "split_counts": {
                    "train": len(train_samples),
                    "val": len(val_samples),
                    "held_out": len(held_out_samples),
                },
                "active_version": active.version,
                "active_snapshot": active.model_dump(),
                "evolution_history": evo_history,
                "held_out_ablation": ablation_summary,
                "held_out_details": ablation_details,
            },
            ensure_ascii=False,
            indent=2,
        )
    )
    print(f"\nSaved full RSI report -> {RUN_DIR / 'report.json'}")


if __name__ == "__main__":
    main()
