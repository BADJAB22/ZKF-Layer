"""
Tests for zkf library.
Run with:  pytest tests/ -v
"""

import math
import secrets
import time

import pytest

from zkf import (
    ZKFNetwork,
    ZKFNode,
    zkf_bind_commit,
    zkf_bind_verify,
    zkf_range_prove,
    zkf_range_verify,
    zkf_adnoise,
    pedersen_commit,
)


# ---------------------------------------------------------------------------
# ZKF-BIND
# ---------------------------------------------------------------------------

class TestZKFBind:
    def test_commit_verify_roundtrip(self):
        state = b"my-ai-state-v1"
        node_id = secrets.token_bytes(32)
        com = zkf_bind_commit(state, node_id, round_k=0)
        assert zkf_bind_verify(state, com)

    def test_wrong_state_fails(self):
        state = b"state-A"
        node_id = secrets.token_bytes(32)
        com = zkf_bind_commit(state, node_id, round_k=0)
        assert not zkf_bind_verify(b"state-B", com)

    def test_wrong_round_fails(self):
        """Replay attack: commitment from round 0 must fail for round 1."""
        state = b"state"
        node_id = secrets.token_bytes(32)
        com = zkf_bind_commit(state, node_id, round_k=0)
        # Tamper the round
        from zkf.crypto import ZKFBindCommitment
        tampered = ZKFBindCommitment(
            value=com.value, nonce=com.nonce,
            node_id=com.node_id, round_k=1, att=com.att
        )
        assert not zkf_bind_verify(state, tampered)

    def test_deterministic_nonce_uniqueness(self):
        """Each call must produce a different nonce (replay resistance)."""
        state = b"state"
        node_id = secrets.token_bytes(32)
        c1 = zkf_bind_commit(state, node_id, round_k=0)
        c2 = zkf_bind_commit(state, node_id, round_k=0)
        assert c1.nonce != c2.nonce
        assert c1.value != c2.value


# ---------------------------------------------------------------------------
# ZKF-RANGE v2
# ---------------------------------------------------------------------------

class TestZKFRange:
    @pytest.mark.parametrize("secret,delta_c", [
        (0, 10),
        (5, 10),
        (10, 10),
        (0, 255),
        (127, 255),
        (255, 255),
        (1, 2),
    ])
    def test_valid_proof_verifies(self, secret, delta_c):
        proof = zkf_range_prove(secret, delta_c)
        assert zkf_range_verify(proof), f"Valid proof rejected for secret={secret}, δ_c={delta_c}"

    def test_out_of_range_raises(self):
        with pytest.raises(ValueError):
            zkf_range_prove(101, 100)

    def test_negative_raises(self):
        with pytest.raises(ValueError):
            zkf_range_prove(-1, 100)

    def test_proof_size_log_n(self):
        """O(log n) proof size: 8-bit range → 3 rounds."""
        proof = zkf_range_prove(50, 255)   # 255 = 8 bits
        assert len(proof.ip_proof.L_vec) <= 8
        assert len(proof.ip_proof.R_vec) <= 8


# ---------------------------------------------------------------------------
# ZKF-ADNOISE
# ---------------------------------------------------------------------------

class TestZKFAdNoise:
    def test_output_shape_preserved(self):
        state = [0.1, 0.2, 0.3, 0.4]
        noised = zkf_adnoise(state, sensitivity=1.0)
        assert len(noised) == len(state)

    def test_noise_magnitude_bounded(self):
        """With high epsilon, noise should be small."""
        state = [1.0] * 16
        noised = zkf_adnoise(state, sensitivity=0.1, epsilon_dp=10.0, delta_dp=1e-5)
        diff = math.sqrt(sum((a - b) ** 2 for a, b in zip(state, noised)))
        # Sigma ≈ 0.01 * 3.02 ≈ 0.03; diff for 16-d ≈ 0.03 * sqrt(16) = 0.12
        assert diff < 1.0, f"Noise too large: {diff:.4f}"

    def test_noise_nonzero(self):
        """DP noise must not be all zeros."""
        state = [0.5] * 8
        noised = zkf_adnoise(state, sensitivity=1.0, epsilon_dp=1.0)
        assert state != noised


# ---------------------------------------------------------------------------
# ZKFNode
# ---------------------------------------------------------------------------

class TestZKFNode:
    def test_fragment_generated(self):
        node = ZKFNode(delta_c=100)
        frag = node.generate_fragment([0.1, 0.2, 0.3], round_k=0)
        assert frag.lcs is True
        assert frag.latency_ms > 0
        assert zkf_range_verify(frag.range_proof)

    def test_fragment_commitment_valid(self):
        node = ZKFNode(delta_c=100)
        frag = node.generate_fragment([0.5, 0.5], round_k=1)
        assert frag.commitment.round_k == 1


# ---------------------------------------------------------------------------
# ZKFNetwork — integration
# ---------------------------------------------------------------------------

class TestZKFNetwork:
    def test_basic_verification(self):
        net = ZKFNetwork(n_nodes=5)
        result = net.verify([0.1, 0.5, 0.9, 0.3])
        assert result.accepted
        assert result.n_valid >= result.quorum
        assert result.quorum == 4   # ⌊2*5/3⌋+1 = 4

    def test_quorum_formula(self):
        for n in [3, 5, 7, 10, 20]:
            net = ZKFNetwork(n_nodes=n)
            assert net.quorum == math.floor(2 * n / 3) + 1

    def test_latency_reasonable(self):
        """Full 5-node network must complete in < 5 seconds (stdlib only)."""
        net = ZKFNetwork(n_nodes=5, delta_c=100)
        t0 = time.perf_counter()
        result = net.verify([0.1, 0.2, 0.3, 0.4, 0.5])
        elapsed = time.perf_counter() - t0
        assert elapsed < 5.0, f"Too slow: {elapsed:.2f}s"
        assert result.accepted

    def test_global_state_shape(self):
        net = ZKFNetwork(n_nodes=3)
        state = [1.0, 2.0, 3.0]
        result = net.verify(state)
        assert len(result.global_state) == len(state)

    def test_multi_round(self):
        net = ZKFNetwork(n_nodes=5)
        results = net.verify_multi_round([0.5, 0.5, 0.5], n_rounds=3)
        assert len(results) == 3
        assert all(r.accepted for r in results)

    def test_single_node_network(self):
        net = ZKFNetwork(n_nodes=1)
        result = net.verify([0.42])
        # Quorum = ⌊2/3⌋+1 = 1; should accept
        assert result.quorum == 1
        assert result.accepted

    def test_output_is_deterministic_shape(self):
        """Output dimension must match input dimension."""
        for d in [1, 4, 16, 64]:
            net = ZKFNetwork(n_nodes=3)
            state = [float(i) / d for i in range(d)]
            result = net.verify(state)
            assert len(result.global_state) == d
