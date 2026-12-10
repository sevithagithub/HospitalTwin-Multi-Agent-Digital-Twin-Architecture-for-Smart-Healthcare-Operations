import numpy as np

def psi(expected, actual, bins=10):
    expected, actual = np.asarray(expected), np.asarray(actual)
    cuts = np.quantile(expected, np.linspace(0, 1, bins + 1))
    cuts[0] -= 1e-9; cuts[-1] += 1e-9
    e = np.histogram(expected, cuts)[0] / len(expected)
    a = np.histogram(actual, cuts)[0] / len(actual)
    e = np.clip(e, 1e-6, None); a = np.clip(a, 1e-6, None)
    return float(np.sum((a-e) * np.log(a/e)))

def drift_status(score):
    return "HIGH_DRIFT" if score >= .25 else "POSSIBLE_DRIFT" if score >= .1 else "STABLE"

if __name__ == "__main__":
    rng = np.random.default_rng(1)
    score = psi(rng.normal(50, 5, 500), rng.normal(53, 7, 500))
    print({"PSI": score, "status": drift_status(score)})
