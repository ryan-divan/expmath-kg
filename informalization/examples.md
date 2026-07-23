# Informalization examples

These are all 16 declarations with `type_syntax` data in
`math-kg-tools/lean-kg/v4.29.0-rc6/tester.json`, rendered by the structural
TeX-oriented informalizer.

## `iLipNNNorm`

```text
for all types \mathbb{k} and X, NormedField(\mathbb{k}) \to PseudoMetricSpace(X) \to (X \to \mathbb{k}) \to X \to \mathbb{R} \to \mathbb{R}_{\ge 0}
```

## `_private.Carleson.LipschitzNorm.0.iLipENorm_le_add._simp_3`

```text
for every type \gamma with EMetricSpace(\gamma), for every x and y: \gamma, (edist(\gamma, x, y) = 0) = (x = y)
```

## `iLipENorm_le_add`

```text
for all types \mathbb{k} and X, for every z: X, for every R: \mathbb{R}, for every C and C^{\prime}: \mathbb{R}_{\ge 0}, for every \varphi: X \to \mathbb{k}, assuming MetricSpace(X) and NormedField(\mathbb{k}), if for every x: X, if x \in ball(X, z, R), then norm(\mathbb{k}, \varphi(x)) \le toReal(C), then if for every x: X, if x \in ball(X, z, R), then for every x^{\prime}: X, if x^{\prime} \in ball(X, z, R), then if x \ne x^{\prime}, then norm(\mathbb{k}, \varphi(x) - \varphi(x^{\prime})) \le (toReal(C^{\prime}) \cdot dist(X, x, x^{\prime})) / R, then iLipENorm(\mathbb{k}, X, \varphi, z, R) \le ofNNReal(C) + ofNNReal(C^{\prime})
```

## `_private.Carleson.LipschitzNorm.0.iLipENorm_le_add._simp_1`

```text
for every type \alpha and sort \iota with CompleteLattice(\alpha), for every f: \iota \to \alpha, for every a: \alpha, (iSup(\alpha, \iota, f) \le a) = (for every i: \iota, f(i) \le a)
```

## `_private.Carleson.LipschitzNorm.0.iLipENorm_le_add._simp_2`

```text
for every type E with NNNorm(E), for every x: E, for every r: \mathbb{R}_{\ge 0}, (enorm(E, x) \le ofNNReal(r)) = (nnnorm(E, x) \le r)
```

## `iLipENorm_le`

```text
for all types \mathbb{k} and X, for every z: X, for every R: \mathbb{R}, for every C: \mathbb{R}_{\ge 0}, for every \varphi: X \to \mathbb{k}, assuming MetricSpace(X) and NormedField(\mathbb{k}), if for every x: X, if x \in ball(X, z, R), then norm(\mathbb{k}, \varphi(x)) \le 2^{-1} \cdot toReal(C), then if for every x: X, if x \in ball(X, z, R), then for every x^{\prime}: X, if x^{\prime} \in ball(X, z, R), then if x \ne x^{\prime}, then norm(\mathbb{k}, \varphi(x) - \varphi(x^{\prime})) \le ((2^{-1} \cdot toReal(C)) \cdot dist(X, x, x^{\prime})) / R, then iLipENorm(\mathbb{k}, X, \varphi, z, R) \le ofNNReal(C)
```

## `_private.Carleson.LipschitzNorm.0.iLipENorm_le._simp_1`

```text
for every type R with Mul(R) and Add(R), if RightDistribClass(R), then for every a, b, and c: R, a \cdot c + b \cdot c = (a + b) \cdot c
```

## `_private.Carleson.LipschitzNorm.0.enorm_le_iLipENorm_of_mem._simp_1`

```text
for every type \alpha and sort \iota with CompleteSemilatticeSup(\alpha), for every a: \alpha, for every s: \iota \to \alpha, (a \le iSup(\alpha, \iota, s)) = (for every b: \alpha, if for every i: \iota, s(i) \le b, then a \le b)
```

## `enorm_le_iLipENorm_of_mem`

```text
for all types \mathbb{k} and X, for every x and z: X, for every R: \mathbb{R}, for every \varphi: X \to \mathbb{k}, assuming MetricSpace(X) and NormedField(\mathbb{k}), if x \in ball(X, z, R), then enorm(\mathbb{k}, \varphi(x)) \le iLipENorm(\mathbb{k}, X, \varphi, z, R)
```

## `_private.Carleson.LipschitzNorm.0.LipschitzOnWith.of_iLipENorm_ne_top._simp_2`

```text
for every type \alpha with PseudoMetricSpace(\alpha), for every x and y: \alpha, (edist(\alpha, x, y) = top(\overline{\mathbb{R}}_{\ge 0})) = \bot
```

## `LipschitzOnWith.of_iLipENorm_ne_top`

```text
for all types \mathbb{k} and X, for every z: X, for every R: \mathbb{R}, for every \varphi: X \to \mathbb{k}, assuming MetricSpace(X) and NormedField(\mathbb{k}), if iLipENorm(\mathbb{k}, X, \varphi, z, R) \ne top(\overline{\mathbb{R}}_{\ge 0}), then LipschitzOnWith(X, \mathbb{k}, iLipNNNorm(\mathbb{k}, X, \varphi, z, R) / toNNReal(R), \varphi, ball(X, z, R))
```

## `iLipNNNorm.eq_1`

```text
for all types \mathbb{k} and X with NormedField(\mathbb{k}) and PseudoMetricSpace(X), for every \varphi: X \to \mathbb{k}, for every x_{0}: X, for every R: \mathbb{R}, iLipNNNorm(\mathbb{k}, X, \varphi, x_{0}, R) = toNNReal(iLipENorm(\mathbb{k}, X, \varphi, x_{0}, R))
```

## `_private.Carleson.LipschitzNorm.0.LipschitzOnWith.of_iLipENorm_ne_top._simp_1`

```text
for every type \alpha with PseudoMetricSpace(\alpha), for every x and y: \alpha, for every \varepsilon: \mathbb{R}, (y \in ball(\alpha, x, \varepsilon)) = (dist(\alpha, y, x) < \varepsilon)
```

## `continuous_of_iLipENorm_ne_top`

```text
for all types \mathbb{k} and X with MetricSpace(X) and NormedField(\mathbb{k}), for every z: X, for every R: \mathbb{R}, for every \varphi: X \to \mathbb{k}, if tsupport(X, \mathbb{k}, \varphi) \subseteq ball(X, z, R), then if iLipENorm(\mathbb{k}, X, \varphi, z, R) \ne top(\overline{\mathbb{R}}_{\ge 0}), then Continuous(X, \mathbb{k}, \varphi)
```

## `norm_le_iLipNNNorm_of_mem`

```text
for all types \mathbb{k} and X, for every x and z: X, for every R: \mathbb{R}, for every \varphi: X \to \mathbb{k}, assuming MetricSpace(X) and NormedField(\mathbb{k}), if iLipENorm(\mathbb{k}, X, \varphi, z, R) \ne top(\overline{\mathbb{R}}_{\ge 0}), then if x \in ball(X, z, R), then norm(\mathbb{k}, \varphi(x)) \le toReal(iLipNNNorm(\mathbb{k}, X, \varphi, z, R))
```

## `norm_le_iLipNNNorm_of_subset`

```text
for all types \mathbb{k} and X, for every x and z: X, for every R: \mathbb{R}, for every \varphi: X \to \mathbb{k}, assuming MetricSpace(X) and NormedField(\mathbb{k}), if iLipENorm(\mathbb{k}, X, \varphi, z, R) \ne top(\overline{\mathbb{R}}_{\ge 0}), then if support(X, \mathbb{k}, \varphi) \subseteq ball(X, z, R), then norm(\mathbb{k}, \varphi(x)) \le toReal(iLipNNNorm(\mathbb{k}, X, \varphi, z, R))
```
