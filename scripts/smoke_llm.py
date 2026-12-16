"""Smoke test for the LLM endpoint + rough knowledge-cutoff self-report.

The self-reported cutoff is NOT reliable; it is only a first hint. A proper
memorization probe (probe/memorization.py) will measure it empirically.
"""

from stock_twin.llm import chat


def main() -> None:
    r = chat(
        [{"role": "user", "content": "用一句话回答：你的训练数据大致截止到哪一年哪一月？"}],
        max_tokens=2048,
    )
    print("answer:", r.content.strip())
    print(f"reasoning_chars={len(r.reasoning)} prompt_tokens={r.prompt_tokens} "
          f"completion_tokens={r.completion_tokens} latency={r.latency_s:.1f}s")

    # Ask about a well-known market event to see what the model "remembers".
    r2 = chat(
        [{"role": "user", "content": "不要联网，仅凭记忆：2024年9月底到10月初，A股上证指数发生了什么？一句话。"}],
        max_tokens=2048,
    )
    print("event recall:", r2.content.strip())


if __name__ == "__main__":
    main()
