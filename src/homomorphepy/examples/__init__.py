"""The worked examples.

Each module exposes ``run()`` returning a result object, so the same
code serves the tests and the rendered documents.

**Simulated examples draw their own data.** Where the setting is a
data-generating process rather than a measurement, each run simulates
afresh: the claim being made is that the encrypted protocol reproduces
the cleartext answer *on whatever data it was given*, which is stronger
than reproducing one stored dataset.

**Measured data is read, not drawn.** The ovarian cancer data used
by :mod:`~homomorphepy.examples.cox`,
:mod:`~homomorphepy.examples.cox_cv`,
:mod:`~homomorphepy.examples.cox_enet` and
:mod:`~homomorphepy.examples.dp` is what it is; there is no draw to
repeat, so every run reads the same values. The clinical table ships
with the package; the expression matrix is read from the public
deposit on first use and verified against a checksum. See
:mod:`homomorphepy.fixtures`.

Ordered by dependency weight:

- :mod:`~homomorphepy.examples.aggregation` — encrypted counting under
  a single-decrypter aggregator (BFV).
- :mod:`~homomorphepy.examples.query_count` — the same count under
  threshold BFV, where no single party can decrypt.
- :mod:`~homomorphepy.examples.mle` — Poisson MLE driven through the
  encrypted channel by an unmodified optimizer.
- :mod:`~homomorphepy.examples.secure_inference` — a lab scoring
  encrypted patient data without seeing it.
- :mod:`~homomorphepy.examples.encrypted_regression` — the same with a
  logistic model, the sigmoid evaluated on encrypted values.
- :mod:`~homomorphepy.examples.similarity` — retrieval across sites
  whose models disagree, under threshold and joint rotation keys.
- :mod:`~homomorphepy.examples.cox` — the study-stratified Cox elastic
  net across twenty sites, single-decrypter or threshold.
- :mod:`~homomorphepy.examples.cox_cv` — the penalty weight of that
  fit chosen by cross-validation across the sites.
- :mod:`~homomorphepy.examples.cox_enet` — the same model fitted by
  consensus ADMM: pooled standardization and an encrypted consensus
  step around per-site cvxpy solves.
- :mod:`~homomorphepy.examples.dp` — the Cox fit with noise added to
  the sites' replies, and consensus ADMM under differential privacy.

Submodules are not imported here: each pulls in the crypto backend,
and ``python -m homomorphepy.examples.mle`` would otherwise warn about
a double import. Import the one you want directly.
"""

__all__ = [
    "aggregation",
    "cox",
    "cox_cv",
    "cox_enet",
    "dp",
    "encrypted_regression",
    "mle",
    "query_count",
    "secure_inference",
    "similarity",
]
