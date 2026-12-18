"""The fixture contracts, asserted from Python.

These tests need no crypto backend by design: the fixture layer is what
lets the Python twin be developed and tested where `openfhe` cannot be
installed, which currently includes macOS.

Reference values below were printed from R independently (17
significant digits) and are compared with `==`, not `approx`. Both
languages read the expression matrix from the same deposit and verify
the same checksum, so the values agree exactly; an approximate
assertion here would hide a difference.

The tests of `TestExpressionMatrix` download the deposit's series
matrix file on the first run and use the cached matrix afterwards.
"""

from __future__ import annotations

import gzip

import numpy as np
import pandas as pd
import pytest

from homomorphepy import (
    FixtureError,
    load_golden,
    load_json,
    load_otta,
    load_otta_gex,
    manifest,
    site_order,
    verify_all,
)
from homomorphepy.fixtures import _matrix_sha256, _read_otta_geo

SITES = [
    "AOC", "AOV", "BRO", "CNI", "DOV", "GER", "HAW", "LAX", "MAY", "NCO",
    "POC", "POL", "RTR", "SEA", "SRF", "TRI", "UKO", "USC", "VAN", "WMH",
]  # fmt: skip
SIZES = [
    572, 71, 73, 65, 660, 11, 64, 28, 365, 421,
    77, 44, 82, 238, 137, 143, 123, 43, 424, 128,
]  # fmt: skip


def test_manifest_declares_schema_and_provenance():
    m = manifest()
    assert m["schema_version"] == 1
    assert m["homomorpheR"]
    assert m["openfhe_R"]
    assert "rpois" in m["rng"]["note"]


def test_every_declared_fixture_matches_its_digest():
    digests = verify_all()
    assert len(digests) >= 10
    assert all(len(v) == 64 for v in digests.values())


def _write_series_matrix(path, ids, genes, table):
    """A file with the layout of a GEO series matrix file.

    `table` has one row per gene and one column per sample, as in the
    deposit.
    """

    def q(v):
        return f'"{v}"'

    lines = [
        '!Series_title\t"A synthetic series"',
        "!Sample_geo_accession\t" + "\t".join(map(q, ids)),
        "!series_matrix_table_begin",
        '"ID_REF"\t' + "\t".join(map(q, ids)),
        *(
            q(g) + "\t" + "\t".join(repr(float(v)) for v in row)
            for g, row in zip(genes, table, strict=True)
        ),
        "!series_matrix_table_end",
    ]
    with gzip.open(path, "wt", encoding="utf-8") as fh:
        fh.write("\n".join(lines) + "\n")


class TestSeriesMatrixReader:
    """The reader and the failure paths, on a synthetic file: no download."""

    IDS = ["GSM1", "GSM2", "GSM3"]
    GENES = ["g1", "g2"]
    TABLE = [[0.1, -2.5, 3.0], [1e-3, 7.25, -0.3]]

    def test_rows_and_columns_are_exchanged_and_values_kept(self, tmp_path):
        f = tmp_path / "series_matrix.txt.gz"
        _write_series_matrix(f, self.IDS, self.GENES, self.TABLE)
        gex, rows, cols = _read_otta_geo(f)
        assert rows == self.IDS and cols == self.GENES
        assert gex.dtype == np.dtype("float64") and gex.flags["C_CONTIGUOUS"]
        assert gex.tolist() == [[0.1, 1e-3], [-2.5, 7.25], [3.0, -0.3]]

    def test_checksum_covers_values_and_names(self, tmp_path):
        gex = np.array(self.TABLE).T
        ref = _matrix_sha256(gex, self.IDS, self.GENES)
        assert _matrix_sha256(gex.copy(order="F"), self.IDS, self.GENES) == ref
        assert _matrix_sha256(gex + 1e-12, self.IDS, self.GENES) != ref
        assert _matrix_sha256(gex, self.IDS[::-1], self.GENES) != ref
        assert _matrix_sha256(gex, self.IDS, self.GENES[::-1]) != ref

    def test_another_matrix_is_rejected_and_nothing_is_kept(self, tmp_path):
        f = tmp_path / "series_matrix.txt.gz"
        _write_series_matrix(f, self.IDS, self.GENES, self.TABLE)
        cache = tmp_path / "cache"
        with pytest.raises(FixtureError, match="checksum"):
            load_otta_gex(cache_dir=cache, file=f)
        assert not cache.exists() or not any(cache.iterdir())

    def test_file_without_the_layout_is_rejected(self, tmp_path):
        f = tmp_path / "other.txt.gz"
        with gzip.open(f, "wt", encoding="utf-8") as fh:
            fh.write("not a series matrix file\n")
        with pytest.raises(FixtureError, match="layout"):
            load_otta_gex(cache_dir=tmp_path / "cache", file=f)
        g = tmp_path / "not_gzip.txt.gz"
        g.write_text("plain text\n")
        with pytest.raises(FixtureError, match="layout"):
            load_otta_gex(cache_dir=tmp_path / "cache", file=g)

    def test_missing_file_is_rejected(self, tmp_path):
        with pytest.raises(FixtureError, match="does not exist"):
            load_otta_gex(cache_dir=tmp_path / "cache", file=tmp_path / "absent.gz")


class TestExpressionMatrix:
    """Exact values, because the fits are compared across languages to 1e-9."""

    def test_shape_and_dtype(self):
        gex, rows, cols = load_otta_gex()
        assert gex.shape == (3769, 513)
        assert gex.dtype == np.dtype("float64")
        assert len(rows) == 3769 and len(cols) == 513

    def test_matrix_is_the_declared_one(self):
        e = manifest()["otta_gex"]
        gex, rows, cols = load_otta_gex()
        assert list(gex.shape) == e["shape"]
        assert _matrix_sha256(gex, rows, cols) == e["sha256"]

    def test_values_are_bit_identical_to_R(self):
        gex, _, _ = load_otta_gex()
        assert list(gex[0, :3]) == [
            -1.1515221710000001,
            -3.4805854919999999,
            -2.8448603029999999,
        ]
        assert gex[3768, 512] == -6.3469837729999998

    def test_column_sums_are_bit_identical(self):
        # The column sums are what a site sends for the pooled
        # standard deviations.
        gex, _, _ = load_otta_gex()
        cs = gex.sum(axis=0)
        assert cs[0] == 1494.3080359480014
        assert cs[1] == -11970.314682994012


class TestClinicalTable:
    def test_shape_and_forced_dtypes(self):
        df = load_otta()
        assert df.shape == (3769, 8)
        assert df["status"].dtype == "int64"
        assert df["time"].dtype == "float64"
        assert list(df["ID"][:2]) == ["GSM3856606", "GSM3856607"]
        for col in ("site", "age", "stage", "tissue"):
            assert isinstance(df[col].dtype, pd.CategoricalDtype)

    def test_float_columns_round_trip_exactly(self):
        df = load_otta()
        assert list(df["time"][:3]) == [3650.0, 2030.0, 977.0]
        assert list(df["signature"][:2]) == [
            -0.064492088000000003,
            -0.042966967000000002,
        ]

    def test_deaths(self):
        assert int(load_otta()["status"].sum()) == 2475

    def test_site_order_is_forced_from_the_manifest(self):
        # Site order is protocol semantics: index 0 is the lead
        # decryptor in the threshold decryption. It is read from the
        # manifest and never inferred from the rows.
        assert site_order() == SITES

    def test_site_sizes(self):
        df = load_otta()
        sizes = df.groupby("site", observed=True, sort=True).size()
        assert list(sizes.index) == SITES
        assert list(sizes) == SIZES

    def test_ids_align_with_expression_rownames(self):
        # The invariant the Cox examples assert before they start.
        df = load_otta()
        _, rows, _ = load_otta_gex()
        assert list(df["ID"]) == rows


class TestSimulatedInputs:
    """Inputs R's RNG produced; numpy cannot regenerate any of them."""

    def test_mle_poisson_counts(self):
        f = load_json("mle_poisson")
        assert f["seed"] == 17822
        assert len(f["y"]) == 40
        assert sum(len(s["y"]) for s in f["sites"]) == 40

    def test_query_count_expectation_is_reproducible_from_the_data(self):
        # The exported expectation must follow from the exported rows,
        # or the fixture is internally inconsistent.
        f = load_json("query_count")
        recomputed = [
            int(
                (
                    (pd.DataFrame(s)["age"] < 50)
                    & (pd.DataFrame(s)["sex"] == "F")
                    & (pd.DataFrame(s)["bm"] < 0.2)
                ).sum()
            )
            for s in f["sites"]
        ]
        assert recomputed == f["expected"]["per_site"]
        assert sum(recomputed) == f["expected"]["total"]

    def test_query_count_is_declared_exact(self):
        # BFV is exact arithmetic: this example asserts ==, never a
        # tolerance, so the fixture must say so.
        f = load_json("query_count")
        assert f["expected"]["exact"] is True
        assert f["expected"]["plaintext_modulus"] == 65537

    def test_regression_training_set_is_aligned(self):
        f = load_json("encrypted_regression")
        assert len(f["age"]) == len(f["biomarker"]) == len(f["outcome"]) == 500

    def test_aggregation_site_sizes(self):
        f = load_json("aggregation_sites")
        assert [len(s["age"]) for s in f["sites"]] == [1000, 500, 1500]

    def test_secure_inference_panel_is_deterministic(self):
        f = load_json("secure_inference")
        assert f["seed"] is None
        assert all(len(v) == 8 for v in f["biomarkers"].values())

    def test_fold_labels_cover_every_patient(self):
        f = load_json("otta_folds")
        assert f["seed"] == 42
        assert len(f["foldid"]) == 3769
        assert set(f["foldid"]) == set(range(1, f["nfolds"] + 1))


class TestGoldenOutputs:
    def test_cox_reference_structure(self):
        g = load_golden("cox_enet_reference")
        assert len(g["beta_reference"]) == 513
        assert int(np.count_nonzero(g["beta_reference"])) == g["n_selected"]
        assert len(g["fit"]["beta"]) == len(g["fit_threshold"]["beta"]) == 513

    def test_shipped_encrypted_fits_agree_within_their_ckks_tolerance(self):
        # One key against threshold keys: the same loop on the same
        # replies, so the two differ by CKKS noise alone.
        g = load_golden("cox_enet_reference")
        d = float(
            np.max(
                np.abs(
                    np.array(g["fit"]["beta"]) - np.array(g["fit_threshold"]["beta"])
                )
            )
        )
        assert g["tolerances"]["beta_enc_vs_clear"].holds(d)
        assert g["fit"]["rounds"] == g["fit_threshold"]["rounds"]

    def test_cox_tolerance_ladder_separates_algorithm_from_crypto(self):
        # The whole point of the ladder: two algorithms stopped by two
        # rules differ by orders of magnitude more than CKKS noise, and
        # reporting one as the other misdiagnoses the failure.
        t = load_golden("cox_enet_reference")["tolerances"]
        assert t["beta_enc_vs_clear"].kind == "ckks"
        assert t["beta_vs_reference"].kind == "statistical"
        assert t["beta_vs_reference"].value > t["beta_enc_vs_clear"].value

    def test_cross_validation_reference_structure(self):
        g = load_golden("cox_cv_reference")
        n = len(g["federated"]["lambda"])
        assert len(g["federated"]["cvm"]) == len(g["reference"]["cvm"]) == n
        assert g["lambda_all"][:n] == g["federated"]["lambda"]
        assert g["federated"]["index_min"] == g["reference"]["index_min"]
        assert g["tolerances"]["index_min"].kind == "set_equality"

    def test_consensus_structure(self):
        g = load_golden("cvxr_consensus_golden")
        assert len(g["z_enc"]) == len(g["z_ref"]) == len(g["gamma_reference"]) == 513
        assert len(g["top8"]) == 8
        assert len(g["trajectory_top"]) == g["n_iter_enc"]
        assert len(g["trajectory_top"][0]) == 8

    def test_consensus_tolerances_are_solver_scale(self):
        # The encrypted and unencrypted ADMM runs differ by what the
        # site solver makes of inputs that differ at the CKKS noise
        # level, so even the within-language tolerance is statistical.
        t = load_golden("cvxr_consensus_golden")["tolerances"]
        assert t["z_enc_vs_z_ref"].kind == "statistical"
        assert t["n_iter"].kind == "iteration_count"


def test_unknown_fixture_is_rejected():
    with pytest.raises(FixtureError, match="not declared"):
        load_json("no_such_fixture")
