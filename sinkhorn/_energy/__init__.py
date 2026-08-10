"""Energy minimisation for NL -> Lean multi-assignment.

A blueprint statement may be formalised by one declaration, by several, or (for
statements with no answer key) by none that we know of.  This package states
that as an energy over binary edge variables and minimises it directly, rather
than ranking each statement's candidates independently.

Import the submodules directly (``from energy import data, model, minimize,
metrics``); this file deliberately re-exports nothing, so that
``energy.minimize`` always means the module and never the function inside it.

See ``energy/README.md`` for the model and the measured numbers.
"""
