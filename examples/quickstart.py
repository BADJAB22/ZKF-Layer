"""
examples/quickstart.py — ZKF Library Quick Start

Demonstrates the three main use cases:
  1. Verify a distributed AI computation with 5 nodes
  2. Use ZKF-RANGE to prove a value is within bounds without revealing it
  3. Use ZKF-BIND to create replay-proof commitments
  4. Add (ε,δ)-DP noise to an AI embedding

Run:
    python examples/quickstart.py
"""

import math
import sys
import os
sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

from zkf import (
    ZKFNetwork,
    ZKFNode,
    zkf_bind_commit,
    zkf_bind_verify,
    zkf_range_prove,
    zkf_range_verify,
    zkf_adnoise,
)


def separator(title: str):
    print(f"\n{'─'*60}")
    print(f"  {title}")
    print('─'*60)


# ─────────────────────────────────────────────────────────────
# 1. Basic distributed verification
# ─────────────────────────────────────────────────────────────
separator("1 · Distributed ZK Verification — 5 nodes")

# Create a network of 5 autonomous nodes
net = ZKFNetwork(n_nodes=5)

# Your AI state: could be model embeddings, logits, parameters, …
ai_state = [0.12, 0.55, 0.88, 0.33, 0.71]

result = net.verify(ai_state, verbose=True)

print(f"\n✓ Accepted       : {result.accepted}")
print(f"  Valid nodes    : {result.n_valid}/{result.n_nodes}  (quorum = {result.quorum})")
print(f"  Latency        : {result.total_latency_ms:.1f} ms")
print(f"  Consensus dim  : {len(result.global_state)}")


# ─────────────────────────────────────────────────────────────
# 2. ZKF-RANGE v2 — prove a value is in [0, δ_c] without revealing it
# ─────────────────────────────────────────────────────────────
separator("2 · ZKF-RANGE v2 — Bulletproofs range proof")

secret_residual = 42   # ‖f_i(x_i) − T_i‖  (private)
delta_c = 100          # LCS correctness threshold (public)

proof = zkf_range_prove(secret_residual, delta_c)
valid = zkf_range_verify(proof)

print(f"  Secret value   : {secret_residual}  (HIDDEN from verifier)")
print(f"  Threshold δ_c  : {delta_c}")
print(f"  Proof rounds   : {len(proof.ip_proof.L_vec)}  (O(log n))")
print(f"  Proof valid    : {valid}")

# Prove an out-of-range value → should fail
try:
    zkf_range_prove(200, 100)
except ValueError as e:
    print(f"  Out-of-range   : caught → {e}")


# ─────────────────────────────────────────────────────────────
# 3. ZKF-BIND — identity-bound replay-proof commitment
# ─────────────────────────────────────────────────────────────
separator("3 · ZKF-BIND — anti-replay commitment")

import secrets
node_id = secrets.token_bytes(32)
state_bytes = b"my-model-embedding-v1"

# Commit
com = zkf_bind_commit(state_bytes, node_id, round_k=7)
print(f"  Commitment     : {com.value.hex()[:24]}…")
print(f"  Round          : {com.round_k}")

# Verify (correct)
ok = zkf_bind_verify(state_bytes, com)
print(f"  Verify correct : {ok}")

# Replay attack: same commitment presented in a different round → rejected
from zkf.crypto import ZKFBindCommitment
tampered = ZKFBindCommitment(
    value=com.value, nonce=com.nonce,
    node_id=com.node_id, round_k=99, att=com.att
)
replay_ok = zkf_bind_verify(state_bytes, tampered)
print(f"  Replay attack  : {replay_ok}  ← must be False")


# ─────────────────────────────────────────────────────────────
# 4. ZKF-ADNOISE — (ε,δ)-Differential Privacy
# ─────────────────────────────────────────────────────────────
separator("4 · ZKF-ADNOISE — adaptive DP noise")

embedding = [0.1 * i for i in range(8)]
noised = zkf_adnoise(embedding, sensitivity=0.5, epsilon_dp=1.0, delta_dp=1e-5)
diff = math.sqrt(sum((a - b) ** 2 for a, b in zip(embedding, noised)))
print(f"  Original       : {[round(v, 3) for v in embedding]}")
print(f"  Noised         : {[round(v, 3) for v in noised]}")
print(f"  ‖noise‖₂       : {diff:.4f}")
print(f"  DP guarantee   : (ε=1.0, δ=1e-5)-differential privacy")


# ─────────────────────────────────────────────────────────────
# 5. Multi-round ADMM consensus
# ─────────────────────────────────────────────────────────────
separator("5 · Multi-round ADMM consensus (3 rounds)")

net10 = ZKFNetwork(n_nodes=10)
state = [0.5] * 6
rounds = net10.verify_multi_round(state, n_rounds=3)

for r in rounds:
    drift = math.sqrt(sum((a - b) ** 2 for a, b in zip(state, r.global_state)))
    print(
        f"  Round {r.round_k}: accepted={r.accepted}  "
        f"valid={r.n_valid}/{r.n_nodes}  "
        f"drift={drift:.4f}  "
        f"latency={r.total_latency_ms:.1f}ms"
    )

print("\n✅  All examples completed successfully.")
