# Introduction

EvolMoves is an MCMC kernel for reconstruction of evolutionary history.
It jointly samples of the phylogenetic tree and multiple sequence alignment of a set of sequences,
using HMM-based sampling algorithms described in the following papers:

- [Holmes & Bruno (2001).](https://doi.org/10.1093/bioinformatics/17.9.803) Evolutionary HMMs: A Bayesian Approach to Multiple Alignment. Bioinformatics, 17(9).
- [Redelings & Suchard (2005).](https://doi.org/10.1080/10635150590947041) Joint Bayesian Estimation of Alignment and Phylogeny. Systematic Biology, 54(3).

The target distribution for the sampler is the posterior over evolutionary histories implied by the Generalized Geometric Indel model (the maximum-entropy continuous-time indel/substitution model for given mean rates and sequence lengths).
The GGI model, in turn, is well approximated by the TKF92 model, as described in the following papers:

- [Thorne, Kishino & Felsenstein (1992).](https://doi.org/10.1080/10635150590947041) Inching toward reality: an improved likelihood model of sequence evolution. J Mol Evol, 34(1).
- [Holmes (2020).](https://doi.org/10.1534/genetics.120.303630) A Model of Indel Evolution by Finite-State, Continuous-Time Machines. Genetics, 216(4).

Further documentation of the kernel, along with discussion of the indel model, can be found in the LaTeX documentation.

# TypeScript

The reference implementation of EvolMoves is in TypeScript.

## Repository structure
- `doc/` Documentation
    - `tex/` LaTeX documentation of underlying algorithms
        - `main.pdf` Main documentation file
            - Rebuild using `make`
    - `typedoc/` TypeDoc documentation of TypeScript functions
        - `index.html` Documentation main page
            - Rebuild using `npm run doc`
- `ts/` TypeScript implementation source files
    - `__tests__/` Unit tests
        - Run using `npm test` ... short for `npm run test`
    - `mcmc.ts` Top level TypeScript entry point for MCMC kernel functions

## Installation

Do `npm install`.
