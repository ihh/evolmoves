//! CLI / manifest support: the embedded options spec + plugin descriptors (generated from the TS registries), manifest builder, launch, BEAST import, composition validation, build provenance, golden fixtures.

pub mod options_spec;
pub(crate) mod options_spec_table;
pub mod web_registry;
pub mod build_info;
// The golden-fixture harness spawns the native binary and reads the filesystem, so it is native-only
// (the wasm build has neither `std::process` nor a filesystem).  Its purpose is test-tier
// independence from TypeScript, which is a native-CLI concern by construction.
#[cfg(not(target_arch = "wasm32"))]
pub mod golden;
// The `kernel` family of the golden harness: frozen HIGH-PRECISION references, so a kernel defect that
// BOTH tiers share has an instrument that can see it.  Native-only for the same reason as `golden`
// (it reads the frozen tree from the filesystem); unlike `golden` it spawns NOTHING.
#[cfg(not(target_arch = "wasm32"))]
pub mod golden_probes;
pub mod plugin_descriptors;
pub mod manifest_builder;
pub mod launch;
pub mod beast_import;
pub mod path_collisions;
pub mod validate_composition;
