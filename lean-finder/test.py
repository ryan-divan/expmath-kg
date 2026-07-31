from client_example import search

results = search(
    r'''
    Let $f$ be a bounded, a.e. measurable function supported on a set of finite measure and let $\alpha>\frac{1}{\mu(X)}\int |f|\,d\mu$.
    Then there exists a bounded a.e. measurable function $g$ supported on a set of finite measure, a countable family of balls $B_{3,j}$ (where we allow $B_{3,1} = X$ in the special case that $\mu(X)<\infty$)
    such that each $x\in X$ is contained in at most $2^{6a}$ of the $B_{3,j}$, and a countable family of a.e. measurable functions $\{b_j\}_{j\in J}$ such that for all $x \in X$
       f(x)= g(x) + \sum_{j} b_j(x)
    and such that the following holds. For almost every $x\in X$,
       |g(x)|\leq 2^{3a} \alpha\,.
    We have
        \int |g(y)|\, d\mu(y)\leq \int |f(y)|\, d\mu(y).
    For every $j$
        \operatorname{supp} b_j \subset B_{3,j}\,.
    For every $j$
        \int_{B_{3,j}} b_j(x)\, d\mu(x)=0,
    and
        \int_{B_{3,j}} |b_j(x)|\, d\mu(x) \leq 2^{2a+1} \alpha \mu(B_{3,j}).
    We have
        \sum_j \mu(B_{3,j})\leq \frac{2^{4a}}{\alpha}\int |f(y)|\, d\mu(y)
    and
    \sum_{j}\int_{B_{3,j}} |b_j(y)|\, d\mu(y)\leq 2 \int |f(y)|\, d\mu(y)\,.''',
    top_k=5,
    version="carleson",
)
for r in results:
    print(r["score"], r["formal_name"], r["path"])