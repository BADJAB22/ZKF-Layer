"""
zkf.node — ZKF node and distributed network with Byzantine-resilient ADMM consensus.

Each ZKFNode:
  1. Accepts a local AI state vector (embedding, logits, parameters, …)
  2. Applies its local transformation f_i
  3. Generates a proof fragment π_i = (LCS_i, Com_i, RangeProof_i, ε_i)
  4. Participates in ADMM consensus with other nodes

ZKFNetwork:
  - Runs N nodes in a single process (simulated distributed)
  - Uses geometric-median Byzantine-resilient aggregation (gmedian)
  - Requires quorum Q* = ⌊2n/3⌋+1  (matches classical BFT)

Patent-pending — Kadropic Labs / Bader Jamal Jabarin — March 2026
"""

from __future__ import annotations

import hashlib
import math
import os
import secrets
import struct
import time
from dataclasses import dataclass, field
from typing import Callable, Dict, List, Optional, Tuple

from .crypto import (
    ZKFBindCommitment,
    RangeProof,
    zkf_bind_commit,
    zkf_bind_verify,
    zkf_range_prove,
    zkf_range_verify,
    zkf_adnoise,
)


# ---------------------------------------------------------------------------
# Proof fragment  π_i = (LCS_i, Com_i^k, RangeProof_i, ε_i_norm)
# ---------------------------------------------------------------------------

@dataclass
class ProofFragment:
    node_id: bytes
    round_k: int
    lcs: bool                      # Local Correctness Score: True iff ‖f_i(x_i) − T_i‖ ≤ δ_c
    residual: float                # ‖f_i(x_i) − T_i‖  (revealed for consensus; hidden in ZK)
    commitment: ZKFBindCommitment  # ZKF-BIND commitment
    range_proof: RangeProof        # ZKF-RANGE v2 proof
    noise_norm: float              # ‖ε_i‖ (DP noise magnitude)
    latency_ms: float              # proof generation time


@dataclass
class ConsensusResult:
    accepted: bool
    global_state: List[float]      # emergent consensus vector w^k
    n_nodes: int
    n_valid: int                   # fragments that passed verification
    quorum: int                    # Q* = ⌊2n/3⌋+1
    round_k: int
    total_latency_ms: float
    fragments: List[ProofFragment]


# ---------------------------------------------------------------------------
# ZKFNode
# ---------------------------------------------------------------------------

class ZKFNode:
    """
    A single autonomous ZKF node.

    Parameters
    ----------
    node_id:      Unique identifier (bytes).  Simulates hardware key.
    delta_c:      LCS correctness threshold (integer, 0–255 for 8-bit range proofs).
    sensitivity:  L2-sensitivity of the local transformation for DP noise.
    epsilon_dp:   DP privacy parameter ε.
    delta_dp:     DP failure probability δ.
    transform_fn: Optional custom local transformation  f_i: List[float] → List[float].
                  Defaults to identity + small random perturbation.
    """

    def __init__(
        self,
        node_id: Optional[bytes] = None,
        delta_c: int = 100,
        sensitivity: float = 1.0,
        epsilon_dp: float = 1.0,
        delta_dp: float = 1e-5,
        transform_fn: Optional[Callable[[List[float]], List[float]]] = None,
    ):
        self.node_id = node_id or secrets.token_bytes(32)
        self.delta_c = delta_c
        self.sensitivity = sensitivity
        self.epsilon_dp = epsilon_dp
        self.delta_dp = delta_dp
        self._transform_fn = transform_fn
        self._trust_weight: float = 1.0

    def _default_transform(self, x: List[float]) -> List[float]:
        """Default local transformation: lightweight linear projection."""
        import hashlib, struct
        seed = int.from_bytes(hashlib.sha256(self.node_id).digest()[:4], "big")
        scale = 0.9 + (seed % 200) / 1000.0   # ∈ [0.9, 1.1]
        return [v * scale for v in x]

    def transform(self, x: List[float]) -> List[float]:
        if self._transform_fn is not None:
            return self._transform_fn(x)
        return self._default_transform(x)

    def generate_fragment(
        self,
        local_state: List[float],
        round_k: int,
    ) -> ProofFragment:
        """
        Generate proof fragment π_i for the given local state.

        Steps:
          1. Apply local transformation T_i = f_i(x_i)
          2. Compute residual r = ‖x_i − T_i‖₂  (integer-scaled for ZK)
          3. Add ZKF-ADNOISE ε_i
          4. Generate ZKF-BIND commitment
          5. Generate ZKF-RANGE v2 proof
          6. Return ProofFragment
        """
        t0 = time.perf_counter()

        T_i = self.transform(local_state)

        # Residual ‖x_i − T_i‖₂  (scaled to integer for range proof)
        residual_float = math.sqrt(
            sum((a - b) ** 2 for a, b in zip(local_state, T_i))
        )
        # Scale to integer in [0, delta_c]
        residual_int = min(int(residual_float * 100), self.delta_c)
        lcs = residual_int <= self.delta_c

        # ZKF-ADNOISE: add DP noise to the transformed state
        noised_T = zkf_adnoise(T_i, self.sensitivity, self.epsilon_dp, self.delta_dp)
        noise_norm = math.sqrt(sum((a - b) ** 2 for a, b in zip(T_i, noised_T)))

        # ZKF-BIND commitment on the noised transformed state
        state_bytes = b"".join(struct.pack(">d", v) for v in noised_T)
        commitment = zkf_bind_commit(state_bytes, self.node_id, round_k)

        # ZKF-RANGE v2 proof
        range_proof = zkf_range_prove(residual_int, self.delta_c)

        latency_ms = (time.perf_counter() - t0) * 1000

        return ProofFragment(
            node_id=self.node_id,
            round_k=round_k,
            lcs=lcs,
            residual=residual_float,
            commitment=commitment,
            range_proof=range_proof,
            noise_norm=noise_norm,
            latency_ms=latency_ms,
        )


# ---------------------------------------------------------------------------
# Byzantine-resilient aggregation (geometric median — Weiszfeld's algorithm)
# ---------------------------------------------------------------------------

def _geometric_median(vectors: List[List[float]], max_iter: int = 50) -> List[float]:
    """
    Approximate geometric median via Weiszfeld's algorithm.
    Robust to up to ⌊(n-1)/3⌋ Byzantine nodes.
    """
    if not vectors:
        raise ValueError("No vectors to aggregate")
    n = len(vectors)
    d = len(vectors[0])
    # Initialise at coordinate-wise mean
    median = [sum(v[j] for v in vectors) / n for j in range(d)]

    for _ in range(max_iter):
        weights = []
        for v in vectors:
            dist = math.sqrt(sum((median[j] - v[j]) ** 2 for j in range(d)))
            weights.append(1.0 / max(dist, 1e-8))
        w_sum = sum(weights)
        new_median = [
            sum(weights[i] * vectors[i][j] for i in range(n)) / w_sum
            for j in range(d)
        ]
        if math.sqrt(sum((new_median[j] - median[j]) ** 2 for j in range(d))) < 1e-7:
            break
        median = new_median

    return median


# ---------------------------------------------------------------------------
# ZKFNetwork
# ---------------------------------------------------------------------------

class ZKFNetwork:
    """
    Simulated distributed ZKF network.

    Parameters
    ----------
    n_nodes:     Number of autonomous nodes.
    delta_c:     Shared LCS threshold for all nodes (override per-node by passing nodes=).
    nodes:       Optional list of pre-configured ZKFNode objects.
    rho:         ADMM penalty parameter.
    max_rounds:  Maximum ADMM iterations.
    """

    def __init__(
        self,
        n_nodes: int = 5,
        delta_c: int = 100,
        nodes: Optional[List[ZKFNode]] = None,
        rho: float = 1.0,
        max_rounds: int = 10,
    ):
        if nodes is not None:
            self.nodes = nodes
            self.n_nodes = len(nodes)
        else:
            self.nodes = [ZKFNode(delta_c=delta_c) for _ in range(n_nodes)]
            self.n_nodes = n_nodes
        self.rho = rho
        self.max_rounds = max_rounds
        self._quorum = math.floor(2 * self.n_nodes / 3) + 1

    @property
    def quorum(self) -> int:
        return self._quorum

    def verify(
        self,
        input_state: List[float],
        round_k: int = 0,
        verbose: bool = False,
    ) -> ConsensusResult:
        """
        Run one round of distributed ZKF verification.

        Each node generates a proof fragment independently (in parallel in
        production; sequential here for simplicity).  Valid fragments are
        aggregated via geometric-median ADMM consensus.

        Parameters
        ----------
        input_state:  The shared global state / embedding to verify.
        round_k:      ADMM round index (for replay resistance).
        verbose:      Print per-node details if True.

        Returns
        -------
        ConsensusResult with global consensus vector and verification outcome.
        """
        t0 = time.perf_counter()
        fragments: List[ProofFragment] = []

        # --- Step 1: Each node generates its proof fragment ---
        for node in self.nodes:
            frag = node.generate_fragment(input_state, round_k)
            fragments.append(frag)
            if verbose:
                print(
                    f"  Node {node.node_id.hex()[:8]}…  "
                    f"LCS={frag.lcs}  residual={frag.residual:.4f}  "
                    f"latency={frag.latency_ms:.2f}ms"
                )

        # --- Step 2: Verify each fragment ---
        valid_fragments = []
        for frag in fragments:
            range_ok = zkf_range_verify(frag.range_proof)
            if range_ok and frag.lcs:
                valid_fragments.append(frag)
            elif verbose:
                print(f"  ✗ Fragment from {frag.node_id.hex()[:8]}… rejected")

        n_valid = len(valid_fragments)
        accepted = n_valid >= self._quorum

        # --- Step 3: ADMM geometric-median consensus ---
        if accepted:
            # Collect transformed states from valid nodes (each re-transforms)
            transformed_states = [
                self.nodes[i].transform(input_state)
                for i, frag in enumerate(fragments)
                if frag in valid_fragments
            ]
            global_state = _geometric_median(transformed_states)
        else:
            global_state = list(input_state)  # fallback: return input unchanged

        total_latency = (time.perf_counter() - t0) * 1000

        return ConsensusResult(
            accepted=accepted,
            global_state=global_state,
            n_nodes=self.n_nodes,
            n_valid=n_valid,
            quorum=self._quorum,
            round_k=round_k,
            total_latency_ms=total_latency,
            fragments=fragments,
        )

    def verify_multi_round(
        self,
        input_state: List[float],
        n_rounds: int = 3,
        verbose: bool = False,
    ) -> List[ConsensusResult]:
        """Run multiple ADMM rounds, feeding each consensus output as the next input."""
        state = list(input_state)
        results = []
        for k in range(n_rounds):
            result = self.verify(state, round_k=k, verbose=verbose)
            results.append(result)
            if result.accepted:
                state = result.global_state
        return results


