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
