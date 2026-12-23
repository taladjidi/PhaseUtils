# Dipoles and clusters

{func}`~PhaseUtils.vortices.classify_vortices` sorts one plane's vortices with
the two rules of
[Reeves, Billam, Anderson and Bradley, Phys. Rev. Lett. 110, 104501 (2013)](https://doi.org/10.1103/PhysRevLett.110.104501)
([arXiv:1209.5824](https://arxiv.org/abs/1209.5824)), stated in its main text
after Fig. 1. Gallery: {doc}`/auto_examples/plot_vortex_clusters`.

## Rule 1: dipoles

> Opposite-sign vortices that are mutual nearest-neighbors constitute a
> dipole and are removed from the algorithm's consideration.

As the paper states, "Rule 1 (2) is applied recursively to all vortices still
under consideration until no more vortices can be added to dipoles (clusters)".
Each dipole leaves, and the rule is applied again to the vortices left, round
after round until one finds no pair
({src}`classify.cpp L333-L364 <native/cpu/classify.cpp#L333-L364>`). In the
code, $j$ pairs with $i$ when they are of opposite signs, in no dipole yet,
and each is at the other's least distance
({src}`classify.cpp L249-L254 <native/cpu/classify.cpp#L249-L254>`); where a
vortex has several nearest opposite-sign neighbours, the pairs are taken in
index order, the lowest first, each vortex once.

## Rule 2: clusters

> Same-sign vortices that are closer to each other than either is to an
> opposite-sign vortex are placed in the same cluster.

The paper applies rule 2 recursively, and clusters are not removed from
consideration: a cluster is the transitive closure of the links. The code
takes that closure as the connected components of the links, in one
union-find, on the vortices in no dipole: $i$ and $j$ of the same sign are
linked when

$$
d_{ij}^2 < \min_{s_l \ne s_i} d_{il}^2
\quad\text{and}\quad
d_{ij}^2 < \min_{s_l \ne s_j} d_{jl}^2 ,
$$

the minima over the opposite-sign vortices left
({src}`classify.cpp L418-L421 <native/cpu/classify.cpp#L418-L421>`), and a
cluster is a connected set of links
({src}`classify.cpp L513-L570 <native/cpu/classify.cpp#L513-L570>`). A vortex
linked to none is a cluster of one. A pair exactly as far apart as one of
them is from an opposite-sign vortex is not linked.

Distances are Euclidean, with no periodic images, compared as
$d^2 = \delta x\,\delta x + \delta y\,\delta y$ in float64, never contracted
to a fused multiply-add, so that every backend takes the same decisions
({src}`classify.cpp L1-L7 <native/cpu/classify.cpp#L1-L7>`).

## The result

`dipoles` holds the pairs $(i, j)$, $i < j$, in the order rule 1 found them;
the clusters are the rows of a sparse matrix, cluster $c$ being
`members[offsets[c]:offsets[c + 1]]`
({src}`vortices.py L54-L73 <PhaseUtils/vortices.py#L54-L73>`).
{func}`~PhaseUtils.vortices.cluster_histogram` counts the clusters by size,
{func}`~PhaseUtils.vortices.cluster_barycenters` returns each cluster's mean
position $\bar{\mathbf r}_c$, and {func}`~PhaseUtils.vortices.cluster_radii`
its members' mean distance to it,
$\frac{1}{|c|}\sum_{i \in c} |\mathbf r_i - \bar{\mathbf r}_c|$
({src}`vortices.py L349-L372 <PhaseUtils/vortices.py#L349-L372>`).
