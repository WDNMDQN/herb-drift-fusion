"""Repeat the development splits, varying only the local co-occurrence signal."""
import csv
import train_v5 as m


def evaluate(t, q):
    data = m.calculate(t, q, m.predict(t, q))
    pool, *params = m.features(t, q, data)
    local = m.local_shift(t, q)
    scores = {
        "V4": params[0],
        "V5": m.score5(*params, 0.28, 0.10, 0.035, 0.28),
        "Pair_without_local": m.variant(*params, local * 0),
        "V5_Pair": m.variant(*params, local),
    }
    def measure(items):
        hits = m.Y[q[:, None], items].sum(1)
        return float((hits * m.W[q] * 0.2).mean())

    popular = m.np.argsort(-m.Y[t].sum(0), kind="stable")[:5]
    return [measure(popular)] + [measure(m.top(pool, s)) for s in scores.values()]


def main():
    cases = [("block", m.tr[:i], m.tr[i:j]) for i, j in m.splits[:-1]]
    cases.append(("shift", *m.domain()))
    cases.extend(("tail", m.tr[:i], m.tr[i:]) for i in [15400, 18000, 21300])
    cases.append(("stress", *m.stress()))
    with open("validation_pair.csv", "w", newline="", encoding="utf-8") as out:
        writer = csv.writer(out)
        writer.writerow(["method", "train_size", "validation_size", "popular",
                         "v4", "v5", "pair_without_local", "v5_pair"])
        for name, t, q in cases:
            row = [name, len(t), len(q), *evaluate(t, q)]
            writer.writerow(row)
            out.flush()
            print(row, flush=True)


if __name__ == "__main__":
    main()
