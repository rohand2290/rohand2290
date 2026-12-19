//! Draws the spectral code graph that `codegraph.py` exports, in 3D, with wgpu.
//!
//! The same scene, choreography and renderer serve two front ends:
//! * `render3d` (src/main.rs): the README image, rendered offscreen (on GitHub's runners,
//!   which have no GPU, through Mesa's lavapipe) into an animated WebP wrapped in an SVG
//!   whose labels follow the nodes, plus a still version for reduced motion;
//! * the interactive page (src/web.rs + web/): the same renderer in WebAssembly on WebGPU
//!   (or WebGL2), with orbiting, hover and click-through to each repository.

pub mod gpu;
pub mod overlay;
pub mod scene;
pub mod story;
#[cfg(target_arch = "wasm32")]
pub mod web;
