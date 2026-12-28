"""Evaluate symptom-based baselines without accessing held-out prescriptions at fit time."""
import csv
from pathlib import Path
import train_v5 as m
from train_v5 import np, normalize, Ridge


def evaluate(t, q):
    x, y = m.X[t], m.Y[t]
    query = m.X[q]

    def metric(score):
        ids = np.argsort(-score, axis=1, kind="stable")[:, :5]
        hits = m.Y[q[:, None], ids].sum(1)
        return np.mean(0.2 * m.W[q] * hits, dtype=float)

    content = normalize(query @ m.B) @ normalize(m.H).T
    ridge = Ridge(alpha=10).fit(x, y).predict(query)
    neighbors = np.empty_like(ridge)
    ref = normalize(x).T
    for start in range(0, len(q), 256):
        rows = slice(start, start + 256)
        sim = normalize(query[rows]) @ ref
        # Include ties at the 50th position; zero similarities carry no weight.
        cutoff = np.partition(sim, -50, axis=1)[:, -50, None]
        sim[sim < cutoff] = 0
        neighbors[rows] = m.csr_matrix(sim) @ y
    return [metric(s) for s in (content, neighbors, ridge)]


if __name__ == "__main__":
    cases = [("block", m.tr[:i], m.tr[i:j]) for i, j in m.splits[:-1]]
    cases.append(("shift", *m.domain()))
    cases.extend(("tail", m.tr[:i], m.tr[i:]) for i in (15400, 18000, 21300))
    cases.append(("stress", *m.stress()))
    reference = Path(__file__).with_name("reference_pair.csv")
    with reference.open(encoding="utf8") as f:
        records = list(csv.DictReader(f))
    for (name, t, q), expected in zip(cases, records, strict=True):
        ids = np.argsort(-m.Y[t].sum(0), kind="stable")[:5]
        popular = (m.Y[q[:, None], ids].sum(1) * m.W[q] * .2).mean()
        if (name != expected["method"] or len(t) != int(expected["train_size"])
                or len(q) != int(expected["validation_size"])
                or abs(popular - float(expected["popular"])) > 1e-7):
            raise ValueError(f"{name}: split differs from reference; check requirements.txt")
    with Path("validation_baselines.csv").open("w", newline="", encoding="utf8") as f:
        out = csv.writer(f)
        out.writerow(["method", "train_size", "validation_size", "content", "knn", "ridge"])
        for name, t, q in cases:
            row = [name, len(t), len(q), *evaluate(t, q)]
            out.writerow(row)
            print(row, flush=True)
