"""Az özellikli modeller için tam (exact) Shapley değerleri.

Shapley değeri, bir tahmindeki "katkıyı" özellikler arasında adil bölüştürür.
Fikir oyun teorisinden gelir: her özellik bir oyuncudur. Bir özelliğin
katkısı, o özelliğin diğer özelliklerin her olası alt kümesine
katıldığında tahmini ortalama ne kadar değiştirdiğidir.

Bir alt kümenin değeri v(S) şöyle hesaplanır: S'deki özellikler açıklanan
kayıttan, geri kalanlar ise arka plan (background) kayıtlarından alınır ve
model çıktılarının ortalaması bulunur. Arka plan, modelin "tipik girdisini"
temsil eder; train verisinden seçilmelidir.

Bizim modelde 3 özellik var (2 sayısal + 1 kategori), yani yalnızca 2^3 = 8
alt küme. Bu yüzden yaklaşık yöntemlere (SHAP kütüphanesi gibi) gerek yok;
sonuç TAM ve ek bağımlılıksız hesaplanır. Kategori tek bir özellik olarak
ele alınır, embedding katmanının iç boyutlarına bölünmez.

Temel garanti (verimlilik): katkıların toplamı =
f(kayıt) - ortalama f(arka plan).
"""

from __future__ import annotations

import math
from collections.abc import Callable
from itertools import combinations

import numpy as np
from numpy.typing import NDArray

MAX_FEATURES = 10  # 2^10 = 1024 alt küme; üstü için tam hesap pahalı.

PredictFn = Callable[[NDArray[np.float64]], NDArray[np.float64]]


def exact_shapley(
    predict: PredictFn,
    record: NDArray,
    background: NDArray,
) -> tuple[NDArray[np.float64], float]:
    """Tek kayıt için tam Shapley değerlerini ve taban değeri döndür.

    predict: (n, d) girdi alıp (n,) çıktı veren fonksiyon.
    record: (d,) açıklanan kayıt.
    background: (m, d) arka plan kayıtları.

    Dönüş: (katkılar (d,), taban değer = ortalama f(arka plan)).
    """
    x = np.asarray(record, dtype=np.float64)
    reference = np.asarray(background, dtype=np.float64)

    if x.ndim != 1 or x.size == 0:
        raise ValueError("Kayıt boş olmayan tek boyutlu olmalıdır.")

    features = x.size
    if features > MAX_FEATURES:
        raise ValueError(f"Tam hesap en fazla {MAX_FEATURES} özellik destekler.")

    if reference.ndim != 2 or reference.shape[1] != features or reference.shape[0] == 0:
        raise ValueError("Arka plan (m, d) biçiminde ve boş olmamalıdır.")

    if not (np.isfinite(x).all() and np.isfinite(reference).all()):
        raise ValueError("Kayıt ve arka plan sonlu sayılar olmalıdır.")

    rows = reference.shape[0]

    def value(subset: tuple[int, ...]) -> float:
        mixed = reference.copy()
        if subset:
            mixed[:, list(subset)] = x[list(subset)]
        outputs = np.asarray(predict(mixed), dtype=np.float64)
        if outputs.shape != (rows,) or not np.isfinite(outputs).all():
            raise ValueError("Model (m,) biçiminde sonlu çıktı üretmelidir.")
        return float(outputs.mean())

    cache: dict[tuple[int, ...], float] = {}
    for size in range(features + 1):
        for subset in combinations(range(features), size):
            cache[subset] = value(subset)

    contributions = np.zeros(features, dtype=np.float64)
    for feature in range(features):
        others = [index for index in range(features) if index != feature]
        for size in range(features):
            weight = (
                math.factorial(size)
                * math.factorial(features - size - 1)
                / math.factorial(features)
            )
            for subset in combinations(others, size):
                with_feature = tuple(sorted((*subset, feature)))
                contributions[feature] += weight * (
                    cache[with_feature] - cache[subset]
                )

    return contributions, cache[()]


def permutation_shapley(
    predict: PredictFn,
    record: NDArray,
    background: NDArray,
    permutations: int = 64,
    seed: int = 0,
) -> tuple[NDArray[np.float64], float]:
    """Sampled (Monte Carlo permutation) Shapley values for many features.

    Each sampled feature order adds features one by one from the background
    to the record; marginal changes are averaged. Antithetic orders (each
    order and its reverse) reduce variance. Efficiency still holds exactly:
    contributions sum to f(record) - mean f(background). Deterministic for a
    given ``seed``. Cost: ``permutations * (d + 1)`` evaluations of the
    background (batched into one model call per order).
    """
    x = np.asarray(record, dtype=np.float64)
    reference = np.asarray(background, dtype=np.float64)
    if x.ndim != 1 or x.size == 0:
        raise ValueError("Kayıt boş olmayan tek boyutlu olmalıdır.")
    features = x.size
    if reference.ndim != 2 or reference.shape[1] != features or reference.shape[0] == 0:
        raise ValueError("Arka plan (m, d) biçiminde ve boş olmamalıdır.")
    if not (np.isfinite(x).all() and np.isfinite(reference).all()):
        raise ValueError("Kayıt ve arka plan sonlu sayılar olmalıdır.")
    if permutations < 2 or permutations % 2:
        raise ValueError("permutations çift ve en az 2 olmalıdır.")

    rows = reference.shape[0]
    rng = np.random.default_rng(seed)
    contributions = np.zeros(features, dtype=np.float64)
    base = 0.0
    for index in range(permutations):
        if index % 2 == 0:
            order = rng.permutation(features)
        else:
            order = order[::-1]
        stacked = np.repeat(reference[None, :, :], features + 1, axis=0)
        for step in range(1, features + 1):
            chosen = order[:step]
            stacked[step][:, chosen] = x[chosen]
        outputs = np.asarray(
            predict(stacked.reshape(-1, features)), dtype=np.float64
        )
        if outputs.shape != ((features + 1) * rows,) or not np.isfinite(outputs).all():
            raise ValueError("Model (m,) biçiminde sonlu çıktı üretmelidir.")
        means = outputs.reshape(features + 1, rows).mean(axis=1)
        base = float(means[0])
        contributions[order] += np.diff(means)
    return contributions / permutations, base
