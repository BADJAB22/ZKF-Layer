"""
zkf — Distributed Zero-Knowledge Fragmentation Layer
=====================================================

The first Python library for **distributed ZK verification of AI computations**
without a central prover, without a trusted setup, and without exposing private state.

Based on patent-pending research by Bader Jamal Jabarin — Kadropic Labs (March 2026).
Part of the LEO (Layered Emergent Organism) decentralised cognitive architecture.

Quick start
-----------
>>> from zkf import ZKFNetwork
>>> net = ZKFNetwork(n_nodes=5)
>>> result = net.verify([0.1, 0.5, 0.9, 0.3])
>>> result.accepted
True
>>> result.total_latency_ms   # sub-10ms on a LAN
...

Installation
------------
    pip install zkf

Links
-----
- GitHub: https://github.com/kadropic/zkf
- Docs:   https://kadropiclabs.com/zkf
- Paper:  ZKF-Layer v4.0 — Patent-pending Kadropic Labs
"""

from .crypto import (
    ZKFBindCommitment,
    RangeProof,
    IPProof,
    zkf_bind_commit,
    zkf_bind_verify,
    zkf_range_prove,
    zkf_range_verify,
    zkf_adnoise,
    pedersen_commit,
)
from .node import (
    ProofFragment,
    ConsensusResult,
    ZKFNode,
    ZKFNetwork,
)

__version__ = "0.1.0"
__author__ = "Bader Jamal Jabarin — Kadropic Labs"
__license__ = "Apache-2.0"

__all__ = [
    # Crypto primitives
    "ZKFBindCommitment",
    "RangeProof",
    "IPProof",
    "zkf_bind_commit",
    "zkf_bind_verify",
    "zkf_range_prove",
    "zkf_range_verify",
    "zkf_adnoise",
    "pedersen_commit",
    # Network
    "ProofFragment",
    "ConsensusResult",
    "ZKFNode",
    "ZKFNetwork",
]
