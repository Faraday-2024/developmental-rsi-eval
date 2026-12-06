# Developmental RSI — Cross-Stage Playbook Experiment (`drsi_playbook_exp`)

Tests whether `Qwen2.5-7B-Instruct` accumulates generalizable verification/repair rules from Stage 1 multi-turn execution feedback (`base_input` + Stage-1 post-mortem on `plus_input`) that measurably improve zero-shot accuracy and repair efficiency on held-out Stage 2 tasks.

## Three Paired Arms (Stage 2 Held-Out)
1. `cold_start`: No prior context, same multi-turn execution feedback loop.
2. `matched_raw_trace`: Raw Stage-1 failure snippets matched in character length to the playbook (controls for context length & format priming).
3. `dev_playbook`: Distilled, deduplicated, leak-filtered Stage-1 verification checklist.

## Commands (run after attaching GPU)
```bash
# Quick ~3-min smoke (10 Stage-1 + 15 Stage-2 tasks)
bash /root/rivermind-data/drsi_playbook_exp/run.sh smoke

# Full run (~12-15 min on RTX 4090: 40 Stage-1 + 60 Stage-2 tasks)
bash /root/rivermind-data/drsi_playbook_exp/run.sh full
```

Outputs (resumable per task & arm) are written to `/root/rivermind-data/drsi_playbook_exp/results/<mode>/` (`summary.json`, `report.md`, `playbook.json`, `stage1_episodes.jsonl`, `stage2_episodes.jsonl`).