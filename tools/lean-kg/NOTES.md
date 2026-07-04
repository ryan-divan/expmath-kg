Lean4 sources are located in ~/.elan/toolchains/

Refer to the lean-toolchain file to figure out which version is relevant.

The best place to figure out how to use Lean's APIs are the lean sources itself.

Our goal is to capture the structure of proofs in the resulting JSON files that this tool is intended to create.  This includes definitions, goal and hypothesis states, types, and tactic
sequences as they appear at the syntax level.  We do not wish to capture the internal proof terms that are used for proof checking since the end goal of the tool is to generate
knowledge graphs based on Lean code - thus we wish to retain as much of the human-facing information as possible.

The target lean to analyze must be built with the same lean toolchain as this tool.  That is a common source of errors.

Example case:

git@github.com:scottnarmstrong/DeGiorgi.git
