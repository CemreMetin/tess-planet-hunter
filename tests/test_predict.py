"""ai/predict.py surum kabul ve has_spoc_dv tasima testi (torch gerekir): python -m tests.test_predict"""
import os
import tempfile
import numpy as np
from ai.predict import score_batches

WEIGHTS = os.path.abspath("ai/weights/astronet_tess.pt")


def _write_batch(path, tic, version, has_dv=None):
    rng = np.random.default_rng(int(tic))
    fields = dict(
        tic_ids=np.array([tic]), global_views=rng.normal(size=(1, 201)).astype(np.float32),
        local_views=rng.normal(size=(1, 61)).astype(np.float32),
        scalars=np.array([[2.5, 0.01, 1.0, 1.0, 5500.0, 3.0]], dtype=np.float32), sde=np.array([10.0], dtype=np.float32),
    )
    if version is not None:
        fields["pipeline_version"] = np.array(version)
    if has_dv is not None:
        fields["has_spoc_dv"] = np.array([has_dv])
    np.savez_compressed(path, **fields)


def test_accepts_v2_v3_skips_v1_and_carries_dv():
    cwd = os.getcwd()
    with tempfile.TemporaryDirectory() as tmp:
        os.chdir(tmp)
        try:
            os.makedirs("pending_candidates")
            _write_batch("pending_candidates/batch_1.npz", "101", None)  # v1: surum alani yok
            _write_batch("pending_candidates/batch_2.npz", "202", "v2")  # v2.1 oncesi: has_spoc_dv yok
            _write_batch("pending_candidates/batch_3.npz", "303", "v3", has_dv=True)
            with np.load(score_batches(weights_path=WEIGHTS), allow_pickle=True) as out:
                got = dict(zip(out["tic_ids"].astype(str), out["has_spoc_dv"].tolist()))
                versions = sorted(out["pipeline_version"].astype(str))
            assert got == {"202": False, "303": True}, got
            assert versions == ["v2", "v3"], versions
        finally:
            os.chdir(cwd)


if __name__ == "__main__":
    test_accepts_v2_v3_skips_v1_and_carries_dv()
    print("OK")
