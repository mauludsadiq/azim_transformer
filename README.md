# azim_transformer_rust (workspace)

**What this is:** a Rust-only, auditable stack that implements:

1) **Transformer decode surface** (logits → masks → softmax(temp) → top-k/top-p → argmax or sampling)  
2) **Instrumentation** (top-k logits, entropy, top1 prob, margin; `trace.jsonl`, `curve.csv`)  
3) **Run-lock** (canonical JSON manifest + SHA-256 digests + trunc64 CID)  
4) **Verified gradients** (XOR MLP + central-difference `--gradcheck` style rel_err)  
5) **SFT/DPO principles** as explicit, auditable loss calculators over JSONL contracts  
6) **Azim canonicalizer + hard policy gates** with a **FardBits** collapse digest invariant:
   `proposal_digest == fardbits(/collapse) digest` and `mu` must match.

---

## Quick start (VS Code)

Open this folder in VS Code. Use Tasks:

- **cargo: build (workspace)**
- **cargo: test (workspace)**
- **run: fardbits (9417)**
- **run: azim (9409)**
- **run: transformer generate (artifacts)**

Or run in terminal:

```bash
cargo build
cargo test
```

---

## Services

### 1) Start FardBits (Rust) on 127.0.0.1:9417

```bash
cargo run -p fardbits --
```

Endpoints:
- `POST /collapse` → `{ "digest": "...", "mu": "e8a3e7ff3a5d14ac" }`
- `POST /verify`  → same digest computation (idempotent)

### 2) Start Azim on 127.0.0.1:9409

```bash
cargo run -p azim --
```

Endpoint:
- `POST /assist/canonicalize`

Example:

```bash
curl -s -X POST http://127.0.0.1:9409/assist/canonicalize \
  -H 'Content-Type: application/json' \
  --data-binary @examples/drug_trial_ok.json | jq
```

Invariant:
- The returned `proposal_digest` equals the digest returned by FardBits for the same draft+provenance.
- `mu` must equal the fixed constant `e8a3e7ff3a5d14ac`.

---

## Transformer demo (inference + tracing + run-lock)

This repo includes a tiny GPT-style transformer inference implementation and a deterministic asset generator.

Generate dummy assets:

```bash
cargo run -p transformer --bin make_dummy_assets -- --out artifacts --seed 7
```

Generate tokens with tracing:

```bash
cargo run -p transformer --bin generate -- \
  --assets artifacts \
  --prompt examples/prompt.txt \
  --out artifacts/out \
  --seed 7 --max-new 40 \
  --temp 0.9 --top-k 20 --top-p 0.95 \
  --min-steps 8 --no-repeat 6
```

Outputs:
- `artifacts/out/output.txt`
- `artifacts/out/trace.jsonl`
- `artifacts/out/curve.csv`
- `artifacts/out/run_lock.json` (canonical JSON, includes CID)

---

## XOR gradcheck kernel

```bash
cargo run -p gradcheck_xor -- --seed 0 --eps 1e-4 --steps 1
```

This prints:
- `loss≈0.125` when outputs hover near 0.5
- `rel_err` for W1,b1,W2,b2 using central differences

---

## SFT/DPO core loss calculators (JSONL contracts)

Masked CE:

```bash
cargo run -p sft_dpo_core -- masked-ce examples/masked_ce.jsonl
```

DPO:

```bash
cargo run -p sft_dpo_core -- dpo examples/dpo.jsonl --beta 0.1
```

---

## Notes

- TLS/certs are intentionally out of process (terminate at your edge/reverse proxy).
- Everything here is deterministic given seeds + canonicalization + fixed hashing rules.
