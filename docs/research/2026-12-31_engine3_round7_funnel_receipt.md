# ENGINE-3 Research Receipt: Round 7 Funnel Counter & Public REFUTE Artifact

- **Lane:** `ENGINE-3` (feeds the `ENGINE` page `REFUTE` stage — *"what really happened in this round"*)
- **Repository / Branch:** `physproof-forge`, branch `gemini/r7-engine-3` (base `92941c5`)
- **Implementation:** [`campaigns/engine3_round7_funnel.py`](../../campaigns/engine3_round7_funnel.py) (pure Python `>= 3.10` standard library, `pyproject.toml` `dependencies = []`, zero third-party packages)
- **Unit Tests:** [`tests/test_engine3_round7_funnel.py`](../../tests/test_engine3_round7_funnel.py) (`26/26` tests PASS)
- **Guard Mutation Coverage:** `16/16` single-guard mutants killed (`0` survived, `0` errors) in [`guards/guard_mutation.py`](../../guards/guard_mutation.py)
- **Public Snapshot Artifact:** [`docs/research/2026-12-31_engine3_round7_funnel.json`](2026-12-31_engine3_round7_funnel.json) (`8,139` bytes, SHA-256 `e6a8aa0f5642b347425470582bbc52cedb5bd5d740e1632dfda5cf3a6b2bd1d6`)
- **Input Snapshot Digest:** `source_log_sha256 = e84b543d8af6fdea8947905746ef59d0c2edda61d554dd92eae0fa7f7777394f` (`341` JSONL rows, UTC window `2026-12-31T22:13:00Z` .. `2027-01-01T10:02:15Z`; read-only input, zero path stored in JSON)
- **Snapshot Scope:** Final Round 7 snapshot (including all Lean lanes, `ASSUME-6`, `ENGINE-1`, and `ENGINE-2` blind audits); the reusable CLI (`python3 -m campaigns.engine3_round7_funnel --in PATH --out PATH`) regenerates the JSON deterministically from any updated `funnel.jsonl`.
- **Cost & Compute:** Local CPU only, **`0.00 CU`** (zero cloud compute).
- **Epistemic Boundary (`kernel_authority == 0`):** Every figure in this receipt and JSON artifact is strictly **`computed_not_proved`**. Nothing here claims or mints a formal proof.

---

## 1. Round 7 Funnel Snapshot Summary (Computed, Not Proved)

| Metric | Value | Notes |
| :--- | ---: | :--- |
| Total JSONL rows parsed | `341` | `unmapped_events == 0` (`unmapped_event_types == []`) |
| Project-event rows | `333` | Across `64` distinct project lane labels |
| Control-statement rows (`controls_counted_apart == true`) | `8` | Strictly separated across `4` control lane labels (`333 + 8 == 341`) |
| `drafted` | `67` | Draft claims logged after initial machine checks |
| `stopped_by_machine` | not logged (`0` rows) | Not a measured zero. Failures of the first machine check were repaired before anyone wrote a row, so their number is unknown |
| `sent_back_by_critic` | `5` | Pre-pin blind-critic rejections (`12` explicit `Q1`–`Q7` tags, `0` untagged) |
| `critic_passed_before_pin` | `19` | `16` `critic_ok` (`13` `critic_ok` + `3` `critics_ok`) + `3` `critic_ok_backtrans_rename` |
| `pinned` | `49` | Statements fixed prior to proving |
| `pin_changed` | `4` | `3` `pin_changed` + `1` `pin changed` |
| `proved` | `64` | Completed proof / deliverable rows |
| `sent_back_by_blind_reader` | `20` | Post-proof blind audit rejections (Lean, warrant, text, or receipt defects) |
| `blind_audit_passed` / `blind_audit_partial_pass` / `audited` | `13` / `1` / `2` | `8` `blind_audit_passed` + `5` `blind_audit_pass`; `1` partial; `2` audited |
| `handed_over` | `48` | `41` `handed_over` + `7` `handed over` |
| `statement_approved` | `5` | Pre-proof statement approvals (`3` `approved_for_proof` + `2` `passed_statement`) |
| `sent_back_by_reviewer` | `1` | `1` `sent_back_by_claude` |
| `passed` | `28` | `27` `passed` + `1` `passed_with_addition_requested` |
| `stopped` | `1` | Clean pause before writing code (not a machine failure) |
| `other_execution_events` | `6` | `1` `built`, `1` `completed`, `1` `campaign_completed`, `1` `computed`, `1` `campaign_computed`, `1` `colab_batch_passed` |

### Accounting Granularity Caveat
`funnel.jsonl` records individual statements in early rows and whole modules or multi-theorem bundles on single lines in later rows. Every count above is therefore an exact event-row count from the append-only log, not a deduplicated theorem count.

---

## 2. Explicit Deterministic Raw-to-Canonical Event Mapping (`unmapped_events == 0`)

Every raw `event` string present in the `341`-row Round 7 log is mapped deterministically in `RAW_EVENT_TO_CANONICAL` (plus planned `stopped_by_machine` spelling variants for future log entries). Unrecognized raw events fail closed via `assert_no_unmapped_events`.

### 2.1 Project Events (`333` rows)

| Raw `event` string(s) | Canonical key | Snapshot count |
| :--- | :--- | ---: |
| `drafted` | `drafted` | `67` |
| `stopped_by_machine`, `stopped by machine`, `stopped by the machine` | `stopped_by_machine` | `0` |
| `critic_ok` (`13`), `critics_ok` (`3`) | `critic_ok` | `16` |
| `critic_ok_backtrans_rename` | `critic_ok_backtrans_rename` | `3` |
| `sent_back_by_critic`, `sent back by critic`, `sent back by a critic` | `sent_back_by_critic` | `5` |
| `pinned` | `pinned` | `49` |
| `pin_changed` (`3`), `pin changed` (`1`) | `pin_changed` | `4` |
| `proved` | `proved` | `64` |
| `stopped` | `stopped` | `1` |
| `sent_back_by_blind_reader`, `sent back by blind reader`, `sent back by a blind reader` | `sent_back_by_blind_reader` | `20` |
| `blind_audit_passed` (`8`), `blind_audit_pass` (`5`) | `blind_audit_passed` | `13` |
| `blind_audit_partial_pass` | `blind_audit_partial_pass` | `1` |
| `audited` | `audited` | `2` |
| `handed_over` (`41`), `handed over` (`7`) | `handed_over` | `48` |
| `sent_back_by_claude` (`1`), `sent_back_by_reviewer` (`0`) | `sent_back_by_reviewer` | `1` |
| `approved_for_proof` (`3`), `passed_statement` (`2`), `statement_approved` (`0`) | `statement_approved` | `5` |
| `passed` (`27`), `passed_with_addition_requested` (`1`) | `passed` | `28` |
| `built` (`1`), `artifact_built` (`0`) | `artifact_built` | `1` |
| `completed` (`1`), `campaign_completed` (`1`) | `campaign_completed` | `2` |
| `computed` (`1`), `campaign_computed` (`1`) | `campaign_computed` | `2` |
| `colab_batch_passed` (`1`), `batch_check_passed` (`0`) | `batch_check_passed` | `1` |

### 2.2 Hidden Control Events (`8` rows — Strictly Counted Apart)

| Raw `event` string | Canonical key | Snapshot count |
| :--- | :--- | ---: |
| `control_caught` | `control_caught` | `3` |
| `control_sound_passed` | `control_sound_passed` | `3` |
| `control_judged` | `control_judged` | `2` |

---

## 3. Critic Batches, Hidden Controls, and Q1–Q7 Breakdown

### 3.1 Hidden Control Separation & Critic Batches Recorded in the Log
- **Direct control rows (`8` total, strictly outside project counts):** `3` `control_caught` (faulty controls rejected for the real reason), `3` `control_sound_passed` (sound controls accepted), and `2` `control_judged` batch-summary rows; `8/8` (`1.0`) direct control rows record full `2/2` critic agreement.
- **Named critic batches in log:** `17` distinct batch identifiers explicitly recorded across log lines (bare letter mentions such as `Batch I` / `Batch J` are merged into their hashed batch IDs rather than double-counted; unlogged batch identifiers are never inferred).
- **Per-line critic ratios:** `62/62` (`1.0`) rows recording an explicit `X/Y` critic ratio report `2/2`.
- **Highest cumulative hidden-control tally recorded in log:** `36/36` (`1.0` pass rate across `18` critic pairs, progressing through `20/20`, `30/30`, `32/32`, `34/34`, and `36/36` in log annotations).

### 3.2 `sent_back_by_critic` Breakdown by Question (`Q1`–`Q7`)

Parsed strictly from `detail` / `details` / `note` fields of `sent_back_by_critic` events (`5` rows total, `0` untagged):

| Question | Plain-Words Meaning | Tag Occurrences (`critic_by_question`) | Distinct Events Mentioning (`critic_events_by_question`) |
| :---: | :--- | ---: | ---: |
| `Q1` | What does each hypothesis actually do in the proof? | `2` | `1` |
| `Q2` | Do the hypotheses together still allow a genuine non-degenerate object? | `3` | `3` |
| `Q3` | Are any boundary, zero, or undefined-domain cases missing? | `2` | `2` |
| `Q4` | Do the chosen types or quantifier orders leave intended cases out? | `0` | `0` |
| `Q5` | Does the formal statement say everything its name and title claim? | `3` | `2` |
| `Q6` | Is the conclusion put in by hand instead of derived? | `2` | `2` |
| `Q7` | Could the statement be proved without capturing the intended problem? | `0` | `0` |
| `untagged` | Critic send-back with no explicit `Q1`–`Q7` tag | `0` | `0` |

---

## 4. Fail-Closed Guards & Verification Results

All five fail-closed guards in [`campaigns/engine3_round7_funnel.py`](../../campaigns/engine3_round7_funnel.py) are verified by positive and negative controls in [`tests/test_engine3_round7_funnel.py`](../../tests/test_engine3_round7_funnel.py) and by `16` single-guard mutants in [`guards/guard_mutation.py`](../../guards/guard_mutation.py):

1. **`assert_zero_leak_funnel_output`** (`4` mutants: `engine3_zero_leak_paths_emails_ips_disabled`, `engine3_zero_leak_hosts_slots_disabled`, `engine3_zero_leak_tokens_thoughts_disabled`, `engine3_zero_leak_external_work_disabled`) — walks every key and string value recursively (plus shared `find_pii_or_local_paths`) to block local paths, emails, IPs, hostnames, account-slot names, tokens/credentials, raw agent thought markers, and external-work / closed-lane phrases.
2. **`assert_controls_separated`** (`3` mutants: `engine3_controls_apart_flag_disabled`, `engine3_controls_total_partition_disabled`, `engine3_controls_project_pollution_disabled`) — enforces `controls_counted_apart == True`, `total_events == project_events + control_events`, zero control-event keys inside project counts, and exact map-sum parity.
3. **`assert_no_unmapped_events`** (`2` mutants: `engine3_unmapped_events_count_disabled`, `engine3_unmapped_raw_key_disabled`) — fails closed on `unmapped_events != 0`, non-empty `unmapped_event_types`, or any raw event key outside `RAW_EVENT_TO_CANONICAL`.
4. **`assert_plain_examples_valid`** (`3` mutants: `engine3_plain_examples_required_keys_disabled`, `engine3_plain_examples_zero_count_honesty_disabled`, `engine3_plain_examples_hygiene_disabled`) — requires exactly `1` concise plain-words example per required `REFUTE` category (`drafted`, `stopped_by_machine`, `sent_back_by_critic`, `pin_changed`, `sent_back_by_blind_reader`, `proved_and_passed`), enforces honest `"none_logged"` reporting for zero-count categories (`stopped_by_machine == 0`), and rejects code identifiers, file paths, lane codes, and outsider/author names.
5. **`assert_epistemic_metadata`** (`4` mutants: `engine3_epistemic_kernel_authority_disabled`, `engine3_epistemic_label_disabled`, `engine3_epistemic_sha256_disabled`, `engine3_epistemic_source_path_key_disabled`) — enforces `kernel_authority == 0`, `epistemic_label == "computed_not_proved"`, valid 64-hex `source_log_sha256`, and zero stored source-path keys.

### Verification Commands & Outcomes

- `python3 -m unittest tests/test_engine3_round7_funnel.py -v` -> **`Ran 26 tests — OK`**
- `python3 -m guards.spdx_audit --repo . --check-pyproject --check-source` -> **`G0-SPDX AUDIT PASSED (pyproject=OK(deps=[]), source=270py)`**
- `python3 -m guards.guard_mutation --repo . --workers 4 --only <16 engine3_* mutant IDs>` -> **`16/16 killed (survived=0, errors=0)`**
