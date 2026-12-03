# Official SpOC-3 instances

These are the **official** graphs of ESA's SpOC-3 challenge *Torso
Decompositions* (GECCO 2024). They are copied **unchanged** from the official
repository <https://github.com/esa/SpOC3>, folder
`Challenge 1 Torso Decompositions/data/`. They are also available on the
Optimise platform. No synthetic instance is used in the experiments. Small
random graphs appear only inside the tests.

| File | Official problem id | n (vertices) | m (edges) | Min / max degree | SHA-256 |
|---|---|---|---|---|---|
| `easy.gr` | small-graph | 1,357 | 2,280 | 1 / 7 | `DBB5F1B1…37B243` |
| `medium.gr` | medium-graph | 1,399 | 13,799 | 3 / 92 | `AD4597CC…F5296D` |
| `hard.gr` | large-graph | 2,426 | 253,895 | 2 / 538 | `17241CB0…EF9C5942` |

**Format.** One edge `u v` per line. Vertices are numbered `0..n-1`, and the
graph is connected. The loader (`src/graph.py`) checks the following for all
three files: two integers per line, no self-loops, no repeated edges,
consecutive ids, and connectivity. All three files pass.

**Licence.** The SpOC-3 repository is distributed under the GNU General Public
License v3.0. A copy of that licence is included as
`LICENSE-SpOC3-GPL-3.0.txt`.
