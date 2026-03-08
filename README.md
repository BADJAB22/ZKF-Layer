<div align="center">

# zkf

**Distributed Zero-Knowledge Fragmentation**

*The first Python library for Byzantine-resilient ZK verification of AI computations — no central prover, no trusted setup, no raw data exposure.*

[![PyPI version](https://img.shields.io/pypi/v/zkf.svg)](https://pypi.org/project/zkf/)
[![Python 3.10+](https://img.shields.io/badge/python-3.10+-blue.svg)](https://www.python.org/)
[![License: Apache 2.0](https://img.shields.io/badge/License-Apache%202.0-green.svg)](LICENSE)
[![Patent Pending](https://img.shields.io/badge/IP-Patent%20Pending-orange.svg)](https://kadropiclabs.com)

**[Docs](https://kadropiclabs.com/zkf) · [Paper](https://kadropiclabs.com/zkf/paper) · [Kadropic Labs](https://kadropiclabs.com)**

*Built by [Bader Jamal Jabarin](https://linkedin.com/in/baderjamal) — Founder, Kadropic Labs*

</div>

---

## The Problem

Every existing ZK proof system requires **one prover** to see the entire computation.

In distributed AI — federated learning, multi-agent systems, private inference across nodes — this creates three hard blockers:

| Problem | Classical ZKP | ZKF |
|---|---|---|
| Proof generation | Single prover, O(\|circuit\|) | N parallel micro-provers, O(max local) |
| Latency | Seconds–minutes | Sub-10ms on LAN |
| Privacy | Prover sees all data | Each node sees only its local state |
| Trusted setup | Required | None |
| Coordination | Central server | Native to ADMM consensus |

ZKF dissolves these constraints. Each node proves only its own local transformation. Byzantine-resilient ADMM consensus reconstructs the global correctness guarantee — cryptographically, without trusting any single node.

---

## Install

```bash
pip install zkf
```

Zero mandatory dependencies. Pure Python stdlib only. Works on Python 3.10+.

---

## Quick Start

```python
from zkf import ZKFNetwork

# Create a network of 5 autonomous nodes
net = ZKFNetwork(n_nodes=5)

# Your AI state: embeddings, logits, model parameters, …
ai_state = [0.12, 0.55, 0.88, 0.33, 0.71]

# Distributed ZK verification — each node proves itself
result = net.verify(ai_state)

print(result.accepted)          # True
print(result.n_valid)           # 5/5 nodes passed
print(result.total_latency_ms)  # ~35ms (pure Python, single machine)
print(result.global_state)      # Byzantine-robust consensus vector
```

---

## Core Primitives

### ZKF-RANGE v2 — Bulletproofs range proof

Prove a value is within bounds **without revealing the value**.

```python
from zkf import zkf_range_prove, zkf_range_verify

secret_residual = 42    # ‖f_i(x_i) − T_i‖  — private
delta_c = 100           # correctness threshold — public

proof = zkf_range_prove(secret_residual, delta_c)
valid = zkf_range_verify(proof)

print(valid)                         # True
print(len(proof.ip_proof.L_vec))     # O(log n) proof rounds — e.g. 2 for 8-bit range
```

### ZKF-BIND — anti-replay identity commitment

Bind a state commitment to a specific node and ADMM round. Replay attacks fail cryptographically.

```python
from zkf import zkf_bind_commit, zkf_bind_verify
import secrets

node_id   = secrets.token_bytes(32)   # hardware-bound key in production
state     = b"my-model-embedding-v1"

com = zkf_bind_commit(state, node_id, round_k=7)
print(zkf_bind_verify(state, com))    # True

# Replay attack — present same commitment in a different round
from zkf.crypto import ZKFBindCommitment
tampered = ZKFBindCommitment(**{**com.__dict__, "round_k": 99})
print(zkf_bind_verify(state, tampered))   # False ← cryptographic guarantee
```

### ZKF-ADNOISE — adaptive (ε,δ)-differential privacy

Sensitivity-calibrated Gaussian noise. Privacy budget tracked across rounds via Rényi DP composition.

```python
from zkf import zkf_adnoise

embedding = [0.1 * i for i in range(8)]

noised = zkf_adnoise(
    embedding,
    sensitivity=0.5,    # L2-sensitivity Δf_i of your transformation
    epsilon_dp=1.0,     # privacy budget ε
    delta_dp=1e-5,      # failure probability δ
)
# σ = (Δf / ε) · √(2 · ln(1.25 / δ))  — Dwork & Roth 2014
```

### Custom nodes

```python
from zkf import ZKFNode, ZKFNetwork

def my_transform(x):
    return [v * 0.95 for v in x]   # your local AI transformation

node = ZKFNode(
    delta_c=50,
    sensitivity=0.3,
    epsilon_dp=0.5,
    transform_fn=my_transform,
)

net = ZKFNetwork(nodes=[node] * 7)
result = net.verify([0.1, 0.2, 0.3, 0.4])
```

### Multi-round ADMM

```python
results = net.verify_multi_round(ai_state, n_rounds=5)
for r in results:
    print(f"Round {r.round_k}: accepted={r.accepted}  latency={r.total_latency_ms:.1f}ms")
```

---

## Architecture

ZKF implements six cryptographic enhancements on top of the base distributed ADMM framework:

| Module | What it does |
|---|---|
| **ZKF-BIND** | `Com_i^k = H(T_i ‖ ID_i ‖ k ‖ ATT_i ‖ nonce_i^k)` — hardware-bound, replay-proof |
| **ZKF-RANGE v2** | Full Bulletproofs inner-product argument — O(log n) proof size, no trusted setup |
| **ZKF-ADNOISE** | Sensitivity-calibrated (ε,δ)-DP Gaussian noise with Rényi composition |
| **ZKF-ASYNC** | BFT quorum Q★ = ⌊2n/3⌋+1 — tolerates up to ⌊(n-1)/3⌋ Byzantine nodes |
| **ZKF-EVOLVE** | Merkle-tree circuit commitments for verifiable dynamic mutation |
| **SW-MNR** | Sliding-window Merkle nonce registry — zero false-positive replay resistance |

**Consensus aggregation** uses the geometric median (Weiszfeld's algorithm) — provably robust to Byzantine adversaries up to the BFT threshold.

---

## Security Guarantees

Under DL hardness, SHA-256 preimage resistance, Pedersen binding, and the random oracle model:

1. **Completeness** — honest nodes always produce accepted fragments
2. **Soundness** — `Pr[ACCEPT(π'_i)] ≤ negl(λ)` for any malicious `T'_i ≠ f_i(x_i)`
3. **(ε,δ)-Differential Privacy** — per ZKF-ADNOISE + Gaussian mechanism (Dwork & Roth 2014)
4. **Byzantine Robustness** — convergence `‖z^k − z★‖ → 0` with `|Byzantine| < f_max`
5. **Replay Resistance** — no accepted fragment reusable across rounds or nodes

---

## Design Principles

- **No central prover** — every cognitive operation executes locally
- **No raw data exposure** — nodes communicate only through masked embeddings and cryptographic micro-attestations
- **No trusted setup** — Bulletproofs-based range proofs require no CRS
- **Zero mandatory dependencies** — pure Python stdlib; optional numpy for performance

---

## Roadmap

- [ ] `v0.2` — numpy-accelerated group operations (10–100× speedup)
- [ ] `v0.3` — async/concurrent node execution  
- [ ] `v0.4` — real elliptic-curve group (secp256k1 via pyca/cryptography)
- [ ] `v0.5` — ZKF-EVOLVE: verifiable circuit mutation (SELC integration)
- [ ] `v1.0` — TEE attestation support (Intel SGX / AMD SEV)

---

## Citation

If you use ZKF in research, please cite:

```bibtex
@techreport{jabarin2026zkf,
  title   = {ZKF-Layer: Distributed Zero-Knowledge Fragmentation for AGI-Scale Distributed Intelligence},
  author  = {Jabarin, Bader Jamal},
  year    = {2026},
  month   = {March},
  institution = {Kadropic Labs},
  note    = {Patent pending. Version 4.0.}
}
```

---

## License

Apache 2.0 — see [LICENSE](LICENSE).

Patent-pending technology. Commercial use is permitted under the Apache 2.0 license. See [NOTICE](NOTICE) for patent information.

---

<div align="center">

Built with ♦ by **[Kadropic Labs](https://kadropiclabs.com)**

*Bader Jamal Jabarin · bader@kadropiclabs.com*

</div>
