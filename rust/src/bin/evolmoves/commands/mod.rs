//! One module per subcommand; each exposes `run(cmd: Cmd)`.

pub(crate) mod launch;
pub(crate) mod import;
pub(crate) mod mcmc;
pub(crate) mod score_msa;
pub(crate) mod capabilities;
pub(crate) mod registry;
pub(crate) mod simulate;
pub(crate) mod posterior_predictive;
pub(crate) mod marginal_likelihood;
pub(crate) mod consensus_tree;
pub(crate) mod consensus_alignment;
pub(crate) mod model_finder;
pub(crate) mod init;
pub(crate) mod calibrate_weights;
pub(crate) mod parse_options;
pub(crate) mod build_manifest;
pub(crate) mod golden;
pub(crate) mod build_info;
