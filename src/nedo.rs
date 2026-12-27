// This Source Code Form is subject to the terms of the Mozilla Public
// License, v. 2.0. If a copy of the MPL was not distributed with this
// file, You can obtain one at https://mozilla.org/MPL/2.0/.
//
// Portions of the graph neural optimizer architecture and normalization formulas
// are clean-room rewritten in Rust from NeDO (Neural Deformable Optimizer):
//   https://github.com/zhojyu/nedo (commit c9134bfb, arXiv:2612.31513)
//   Licensed under the Apache License, Version 2.0
//   http://www.apache.org/licenses/LICENSE-2.0
//
// Divide and Truncate (DAT) collision truncation used in subsequent stages is
// adapted from Newton (https://github.com/newton-physics/newton), also
// licensed under the Apache License, Version 2.0.
//
// No pretrained checkpoints, SMPL bodies, HOOD garments, or ContourCraft assets
// are included or referenced in this repository.

//! NeDO-style neural deformable optimizer primitives for [`Cloth`].
//!
//! Day-1 scope (runs beside [`Cloth::step`], does not replace it):
//! 1. Exact potential energy and analytic gradients for Savile's implicit-Euler
//!    inertia/gravity/drag, anisotropic warp/weft/bias membrane stretch (with
//!    compression buckling), and Bergou quadratic hinge bending (with frozen
//!    plastic crease offset `set`).
//! 2. Exact 113,574-parameter [`NedoNet`] forward pass (`width = 96`, 1
//!    [`MeanGraphBlock`], 9 scaled node features + 1-ring neighbor mean via CSR
//!    adjacency from `Cloth::edge_list()`), producing per-vertex moves and
//!    per-garment adaptive step scales.

use crate::solver::{Cloth, Hinge, Weave};
use bevy_math::{DVec3, Vec3};

/// Hidden width of NeDO's published single-block graph optimizer.
pub const NEDO_WIDTH: usize = 96;
/// Number of input channels per vertex (`[g, last_g, last_dx]`, each 3D).
pub const NEDO_IN_FEATURES: usize = 9;
/// Exact parameter count of `LearnedOptimizer(width=96, depth=1)`.
pub const NEDO_PARAM_COUNT: usize = 113_574;
/// Floor applied to per-component log step scale (`nedo/nn/network.py`).
pub const MIN_LOG_SCALE: f32 = -20.0;
/// Default initial per-axis step scale (`nedo/nn/network.py`).
pub const DEFAULT_INITIAL_SCALE: f32 = 1.0e-4;
/// PyTorch `nn.LayerNorm` default epsilon.
const LN_EPS: f64 = 1.0e-5;
/// Exact match to `torch.finfo(torch.float32).tiny`.
const F32_TINY: f64 = f32::MIN_POSITIVE as f64;

/// Breakdown of Savile's smooth elastic + inertial potential energy (joules).
#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub struct EnergyTerms {
    pub inertia: f64,
    pub stretch: f64,
    pub shear: f64,
    pub bend: f64,
}

impl EnergyTerms {
    #[must_use]
    pub fn total(&self) -> f64 {
        self.inertia + self.stretch + self.shear + self.bend
    }
}

/// Computes the implicit-Euler predictive positions `y_pred` for step `h` seconds:
/// `y_i = x_i + h * v_i * exp(-drag * h) + h^2 * g` for free vertices, `x_i` for pinned.
#[must_use]
pub fn predicted_positions(cloth: &Cloth, h: f32) -> Vec<Vec3> {
    let slow = (-cloth.drag * h).exp();
    let h_f = h;
    let h2 = h * h;
    cloth
        .at
        .iter()
        .zip(&cloth.speed)
        .zip(&cloth.light)
        .map(|((&x, &v), &light)| {
            if light > 0.0 {
                x + v * (h_f * slow) + cloth.gravity * h2
            } else {
                x
            }
        })
        .collect()
}

/// Computes one unit normal per hinge for freezing plastic crease target `set`
/// across inner optimization rounds (matches `Cloth::bend`).
#[must_use]
pub fn hinge_normals(cloth: &Cloth, x: &[Vec3]) -> Vec<Vec3> {
    cloth
        .hinge_elements()
        .iter()
        .map(|g| {
            let [a, b, c, d] = g.ids.map(|i| x[i as usize]);
            ((b - a).cross(c - a) + (d - a).cross(b - a)).normalize_or_zero()
        })
        .collect()
}

/// Evaluates Savile's potential energy and analytic gradient in `f64` precision.
///
/// Matches:
/// - Implicit-Euler inertia + gravity + drag: `m_i / (2 h^2) ||x_i - y_i||^2`
/// - Anisotropic weft/warp stretch (`Weave`): `0.5 * k_eff * (l - 1)^2` with
///   compression buckling compliance multiplier `3.0` (`k_eff /= 3.0`) when `l < 1.0`
/// - Bias shear (`Weave`): `0.5 * k_eff_bias * (f_u . f_v)^2`
/// - Bergou quadratic hinge bending (`Hinge`): `0.5 * k_b * ||sum k_j x_j - n0 * set||^2`
///
/// Pinned vertices (`cloth.light[i] <= 0.0`) receive strictly zero gradient.
pub fn energy_and_grad_f64(
    cloth: &Cloth,
    x: &[DVec3],
    y_pred: &[DVec3],
    h: f64,
    frozen_normals: &[DVec3],
    grad: &mut [DVec3],
) -> EnergyTerms {
    let n = cloth.at.len();
    assert_eq!(x.len(), n, "x length must match cloth vertex count");
    assert_eq!(y_pred.len(), n, "y_pred length must match cloth vertex count");
    assert_eq!(grad.len(), n, "grad length must match cloth vertex count");
    assert_eq!(
        frozen_normals.len(),
        cloth.hinge_elements().len(),
        "frozen_normals length must match hinge count"
    );
    assert!(h > 0.0 && h.is_finite(), "step h must be positive and finite");

    grad.fill(DVec3::ZERO);
    let mut terms = EnergyTerms::default();

    // 1. Implicit-Euler inertia / gravity / drag.
    let inv_h2 = 1.0 / (h * h);
    for i in 0..n {
        let light = f64::from(cloth.light[i]);
        if light > 0.0 {
            let mass = 1.0 / light;
            let diff = x[i] - y_pred[i];
            let k = mass * inv_h2;
            terms.inertia += 0.5 * k * diff.length_squared();
            grad[i] += diff * k;
        }
    }

    // 2. Anisotropic weft/warp stretch (with compression buckling) and bias shear.
    for w in cloth.weave_elements() {
        accumulate_weave(w, x, grad, &mut terms);
    }

    // 3. Bergou quadratic hinge bending with frozen plastic crease offset `set`.
    for (g, &n0) in cloth.hinge_elements().iter().zip(frozen_normals) {
        accumulate_hinge(g, n0, x, grad, &mut terms);
    }

    // Enforce Dirichlet boundary condition on pinned vertices.
    for i in 0..n {
        if cloth.light[i] <= 0.0 {
            grad[i] = DVec3::ZERO;
        }
    }

    terms
}

/// Evaluates Savile's potential energy and analytic gradient using `Vec3` buffers
/// (accumulates internally in `f64` to avoid cancellation on stiff fabrics like denim).
pub fn energy_and_grad(
    cloth: &Cloth,
    x: &[Vec3],
    y_pred: &[Vec3],
    h: f32,
    frozen_normals: &[Vec3],
    grad: &mut [Vec3],
) -> EnergyTerms {
    let x_d: Vec<DVec3> = x.iter().copied().map(Vec3::as_dvec3).collect();
    let y_d: Vec<DVec3> = y_pred.iter().copied().map(Vec3::as_dvec3).collect();
    let n_d: Vec<DVec3> = frozen_normals.iter().copied().map(Vec3::as_dvec3).collect();
    let mut g_d = vec![DVec3::ZERO; cloth.at.len()];
    let terms = energy_and_grad_f64(cloth, &x_d, &y_d, f64::from(h), &n_d, &mut g_d);
    for (out, g) in grad.iter_mut().zip(g_d) {
        *out = g.as_vec3();
    }
    terms
}

#[inline]
fn accumulate_weave(w: &Weave, x: &[DVec3], grad: &mut [DVec3], terms: &mut EnergyTerms) {
    let [a, b, c] = w.ids.map(|i| i as usize);
    let e1 = x[b] - x[a];
    let e2 = x[c] - x[a];
    let u = w.u.as_dvec2();
    let v = w.v.as_dvec2();

    // Weft (k=0) and warp (k=1) stretch with Savile's compression buckling rule.
    for (k, r) in [u, v].into_iter().enumerate() {
        let f = e1 * r.x + e2 * r.y;
        let len = f.length();
        let base_soft = f64::from(w.soft[k]).max(1.0e-30);
        let soft = if len < 1.0 { base_soft * 3.0 } else { base_soft };
        let stiffness = 1.0 / soft;
        let strain = len - 1.0;
        terms.stretch += 0.5 * stiffness * strain * strain;

        let dir = if len > 1.0e-12 { f / len } else { DVec3::ZERO };
        let coeff = stiffness * strain;
        let g1 = dir * (coeff * r.x);
        let g2 = dir * (coeff * r.y);
        let g0 = -(g1 + g2);
        grad[a] += g0;
        grad[b] += g1;
        grad[c] += g2;
    }

    // Bias shear: 0.5 * k_uv * (f_u . f_v)^2.
    let fu = e1 * u.x + e2 * u.y;
    let fv = e1 * v.x + e2 * v.y;
    let shear = fu.dot(fv);
    let k_uv = 1.0 / f64::from(w.soft[2]).max(1.0e-30);
    terms.shear += 0.5 * k_uv * shear * shear;

    let coeff = k_uv * shear;
    let g1 = (fv * u.x + fu * v.x) * coeff;
    let g2 = (fv * u.y + fu * v.y) * coeff;
    let g0 = -(g1 + g2);
    grad[a] += g0;
    grad[b] += g1;
    grad[c] += g2;
}

#[inline]
fn accumulate_hinge(
    g: &Hinge,
    n0: DVec3,
    x: &[DVec3],
    grad: &mut [DVec3],
    terms: &mut EnergyTerms,
) {
    let ids = g.ids.map(|i| i as usize);
    let ks = g.k.map(f64::from);
    let k_b = 1.0 / f64::from(g.soft).max(1.0e-30);
    let mut r = -n0 * f64::from(g.set);
    for j in 0..4 {
        r += x[ids[j]] * ks[j];
    }
    terms.bend += 0.5 * k_b * r.length_squared();
    for j in 0..4 {
        grad[ids[j]] += r * (k_b * ks[j]);
    }
}

/// CSR graph adjacency and connected components matching NeDO's `MeshGraph`.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct MeshGraph {
    pub neighbors: Vec<u32>,
    pub row_ptr: Vec<u32>,
    pub component_ids: Vec<u32>,
    pub component_lengths: Vec<u32>,
}

impl MeshGraph {
    /// Builds an undirected CSR graph and connected components from `Cloth::edge_list()`.
    #[must_use]
    pub fn from_cloth(cloth: &Cloth) -> Self {
        Self::from_edges(cloth.edge_list(), cloth.at.len())
    }

    /// Builds an undirected CSR graph and connected components from undirected edge pairs.
    #[must_use]
    pub fn from_edges(edges: &[[u32; 2]], vertices: usize) -> Self {
        let mut deg = vec![0u32; vertices];
        for &[a, b] in edges {
            let (au, bu) = (a as usize, b as usize);
            if au < vertices && bu < vertices && au != bu {
                deg[au] += 1;
                deg[bu] += 1;
            }
        }
        let mut row_ptr = Vec::with_capacity(vertices + 1);
        row_ptr.push(0);
        for &d in &deg {
            row_ptr.push(row_ptr[row_ptr.len() - 1] + d);
        }
        let total = *row_ptr.last().unwrap_or(&0) as usize;
        let mut neighbors = vec![0u32; total];
        let mut cursor = row_ptr[..vertices].to_vec();
        for &[a, b] in edges {
            let (au, bu) = (a as usize, b as usize);
            if au < vertices && bu < vertices && au != bu {
                neighbors[cursor[au] as usize] = b;
                cursor[au] += 1;
                neighbors[cursor[bu] as usize] = a;
                cursor[bu] += 1;
            }
        }
        // Sort each row for deterministic neighbor ordering regardless of HashMap iteration order.
        for v in 0..vertices {
            let s = row_ptr[v] as usize;
            let e = row_ptr[v + 1] as usize;
            neighbors[s..e].sort_unstable();
        }

        // Connected components via disjoint-set union.
        let mut parent: Vec<usize> = (0..vertices).collect();
        let find = |parent: &mut [usize], mut x: usize| {
            while parent[x] != x {
                parent[x] = parent[parent[x]];
                x = parent[x];
            }
            x
        };
        for &[a, b] in edges {
            let (au, bu) = (a as usize, b as usize);
            if au < vertices && bu < vertices {
                let ra = find(&mut parent, au);
                let rb = find(&mut parent, bu);
                if ra != rb {
                    let (lo, hi) = if ra < rb { (ra, rb) } else { (rb, ra) };
                    parent[hi] = lo;
                }
            }
        }
        let mut root_to_comp = vec![u32::MAX; vertices];
        let mut component_ids = vec![0u32; vertices];
        let mut component_lengths = Vec::new();
        for v in 0..vertices {
            let r = find(&mut parent, v);
            if root_to_comp[r] == u32::MAX {
                root_to_comp[r] = component_lengths.len() as u32;
                component_lengths.push(0u32);
            }
            let cid = root_to_comp[r];
            component_ids[v] = cid;
            component_lengths[cid as usize] += 1;
        }
        if vertices == 0 {
            component_lengths.push(0);
        }

        Self {
            neighbors,
            row_ptr,
            component_ids,
            component_lengths,
        }
    }

    #[must_use]
    pub fn num_components(&self) -> usize {
        self.component_lengths.len().max(1)
    }

    /// Computes mean over each vertex's 1-ring neighbors (zero vector if degree == 0).
    fn neighbor_mean(&self, x: &[f64], width: usize, out: &mut [f64]) {
        let n = self.row_ptr.len().saturating_sub(1);
        debug_assert_eq!(x.len(), n * width);
        debug_assert_eq!(out.len(), n * width);
        for v in 0..n {
            let start = self.row_ptr[v] as usize;
            let end = self.row_ptr[v + 1] as usize;
            let dst = &mut out[v * width..(v + 1) * width];
            dst.fill(0.0);
            if end > start {
                for &nb in &self.neighbors[start..end] {
                    let src = &x[nb as usize * width..(nb as usize + 1) * width];
                    for c in 0..width {
                        dst[c] += src[c];
                    }
                }
                let inv = 1.0 / (end - start) as f64;
                for c in 0..width {
                    dst[c] *= inv;
                }
            }
        }
    }
}

/// Optimization history carried between inner NeDO rounds.
#[derive(Clone, Debug, PartialEq)]
pub struct NedoHistory {
    pub last_gradient: Vec<Vec3>,
    pub last_update: Vec<Vec3>,
    /// Per-component log step scale `[sx, sy, sz]`, clamped to `>= MIN_LOG_SCALE`.
    pub log_scale: Vec<Vec3>,
}

impl NedoHistory {
    #[must_use]
    pub fn zeros(vertices: usize, num_components: usize, initial_scale: f32) -> Self {
        let log_s = initial_scale.max(f32::MIN_POSITIVE).ln();
        Self {
            last_gradient: vec![Vec3::ZERO; vertices],
            last_update: vec![Vec3::ZERO; vertices],
            log_scale: vec![Vec3::splat(log_s); num_components.max(1)],
        }
    }
}

/// Output of one [`NedoNet::forward`] round.
#[derive(Clone, Debug, PartialEq)]
pub struct NedoStep {
    /// Per-vertex displacement update `exp(log_scale[comp]) * direction`.
    pub moves: Vec<Vec3>,
    /// Normalized per-vertex direction before scaling (`tanh` output in `[-1, 1]^3`).
    pub directions: Vec<Vec3>,
    /// Per-component scalar step length `alpha` (geometric mean of per-axis step scales).
    pub alpha: Vec<f32>,
    /// Updated history for the next optimization round.
    pub history: NedoHistory,
}

/// Exact parameter slice offsets inside the flat 113,574-float [`NedoNet`] buffer.
#[derive(Clone, Copy, Debug)]
struct WeightOffsets {
    enc0_w: usize, // [96, 9]
    enc0_b: usize, // [96]
    enc1_w: usize, // [96, 96]
    enc1_b: usize, // [96]
    b_ln1_w: usize, // [96]
    b_ln1_b: usize, // [96]
    b_proj_w: usize, // [96, 96]
    b_proj_b: usize, // [96]
    b_ln2_w: usize, // [96]
    b_ln2_b: usize, // [96]
    b_mlp0_w: usize, // [384, 96]
    b_mlp0_b: usize, // [384]
    b_mlp1_w: usize, // [96, 384]
    b_mlp1_b: usize, // [96]
    out_ln_w: usize, // [96]
    out_ln_b: usize, // [96]
    dir0_w: usize, // [96, 96]
    dir0_b: usize, // [96]
    dir1_w: usize, // [3, 96]
    dir1_b: usize, // [3]
    scl0_w: usize, // [96, 96]
    scl0_b: usize, // [96]
    scl1_w: usize, // [3, 96]
    scl1_b: usize, // [3]
    total: usize,
}

const OFFSETS: WeightOffsets = {
    let w = NEDO_WIDTH;
    let mlp = 4 * w;
    let mut cur = 0usize;

    let enc0_w = cur; cur += w * NEDO_IN_FEATURES;
    let enc0_b = cur; cur += w;
    let enc1_w = cur; cur += w * w;
    let enc1_b = cur; cur += w;

    let b_ln1_w = cur; cur += w;
    let b_ln1_b = cur; cur += w;
    let b_proj_w = cur; cur += w * w;
    let b_proj_b = cur; cur += w;
    let b_ln2_w = cur; cur += w;
    let b_ln2_b = cur; cur += w;
    let b_mlp0_w = cur; cur += mlp * w;
    let b_mlp0_b = cur; cur += mlp;
    let b_mlp1_w = cur; cur += w * mlp;
    let b_mlp1_b = cur; cur += w;

    let out_ln_w = cur; cur += w;
    let out_ln_b = cur; cur += w;

    let dir0_w = cur; cur += w * w;
    let dir0_b = cur; cur += w;
    let dir1_w = cur; cur += 3 * w;
    let dir1_b = cur; cur += 3;

    let scl0_w = cur; cur += w * w;
    let scl0_b = cur; cur += w;
    let scl1_w = cur; cur += 3 * w;
    let scl1_b = cur; cur += 3;

    WeightOffsets {
        enc0_w,
        enc0_b,
        enc1_w,
        enc1_b,
        b_ln1_w,
        b_ln1_b,
        b_proj_w,
        b_proj_b,
        b_ln2_w,
        b_ln2_b,
        b_mlp0_w,
        b_mlp0_b,
        b_mlp1_w,
        b_mlp1_b,
        out_ln_w,
        out_ln_b,
        dir0_w,
        dir0_b,
        dir1_w,
        dir1_b,
        scl0_w,
        scl0_b,
        scl1_w,
        scl1_b,
        total: cur,
    }
};

/// Single-block NeDO graph optimizer (`LearnedOptimizer(width=96, depth=1)`).
///
/// Stored as a single flat row-major `Vec<f32>` of length [`NEDO_PARAM_COUNT`] (`113_574`)
/// matching PyTorch parameter order in `nedo/nn/network.py`.
#[derive(Clone, Debug)]
pub struct NedoNet {
    weights: Vec<f32>,
}

impl NedoNet {
    /// Loads a flat row-major parameter buffer matching PyTorch state dict order.
    pub fn from_flat_weights(weights: Vec<f32>) -> Result<Self, &'static str> {
        if OFFSETS.total != NEDO_PARAM_COUNT {
            return Err("internal parameter layout mismatch");
        }
        if weights.len() != NEDO_PARAM_COUNT {
            return Err("expected exactly 113,574 weights for NedoNet(width=96, depth=1)");
        }
        if !weights.iter().all(|v| v.is_finite()) {
            return Err("NedoNet weights contain NaN or Inf");
        }
        Ok(Self { weights })
    }

    /// Creates a deterministic initialized network matching NeDO's final-layer init:
    /// `direction_head[-1]` = 0, `scale_head[-1]` weight = 0 and bias = `ln(3.0)` so
    /// the initial step-scale controller outputs `0.0`.
    #[must_use]
    pub fn new_deterministic(seed: u64) -> Self {
        assert_eq!(OFFSETS.total, NEDO_PARAM_COUNT);
        let mut weights = vec![0.0f32; NEDO_PARAM_COUNT];
        let mut state = seed ^ 0x9E37_79B9_7F4A_7C15;
        let mut next_u = || {
            state = state
                .wrapping_mul(6364136223846793005)
                .wrapping_add(1442695040888963407);
            let bits = (state >> 40) as u32;
            (bits as f32 / (1u32 << 24) as f32) * 2.0 - 1.0
        };

        let init_linear = |buf: &mut [f32], w_off: usize, b_off: usize, out_d: usize, in_d: usize, rng: &mut dyn FnMut() -> f32| {
            let bound = 1.0 / (in_d as f32).sqrt();
            for v in &mut buf[w_off..w_off + out_d * in_d] {
                *v = rng() * bound;
            }
            for v in &mut buf[b_off..b_off + out_d] {
                *v = rng() * bound;
            }
        };
        let init_ln = |buf: &mut [f32], w_off: usize, b_off: usize, d: usize| {
            buf[w_off..w_off + d].fill(1.0);
            buf[b_off..b_off + d].fill(0.0);
        };

        let w = NEDO_WIDTH;
        init_linear(&mut weights, OFFSETS.enc0_w, OFFSETS.enc0_b, w, NEDO_IN_FEATURES, &mut next_u);
        init_linear(&mut weights, OFFSETS.enc1_w, OFFSETS.enc1_b, w, w, &mut next_u);
        init_ln(&mut weights, OFFSETS.b_ln1_w, OFFSETS.b_ln1_b, w);
        init_linear(&mut weights, OFFSETS.b_proj_w, OFFSETS.b_proj_b, w, w, &mut next_u);
        init_ln(&mut weights, OFFSETS.b_ln2_w, OFFSETS.b_ln2_b, w);
        init_linear(&mut weights, OFFSETS.b_mlp0_w, OFFSETS.b_mlp0_b, 4 * w, w, &mut next_u);
        init_linear(&mut weights, OFFSETS.b_mlp1_w, OFFSETS.b_mlp1_b, w, 4 * w, &mut next_u);
        init_ln(&mut weights, OFFSETS.out_ln_w, OFFSETS.out_ln_b, w);
        init_linear(&mut weights, OFFSETS.dir0_w, OFFSETS.dir0_b, w, w, &mut next_u);
        init_linear(&mut weights, OFFSETS.scl0_w, OFFSETS.scl0_b, w, w, &mut next_u);

        // Zero-init final heads per `LearnedOptimizer.__init__`.
        weights[OFFSETS.dir1_w..OFFSETS.dir1_w + 3 * w].fill(0.0);
        weights[OFFSETS.dir1_b..OFFSETS.dir1_b + 3].fill(0.0);
        weights[OFFSETS.scl1_w..OFFSETS.scl1_w + 3 * w].fill(0.0);
        weights[OFFSETS.scl1_b..OFFSETS.scl1_b + 3].fill(3.0_f32.ln());

        Self { weights }
    }

    #[must_use]
    pub fn param_count(&self) -> usize {
        self.weights.len()
    }

    #[must_use]
    pub fn as_flat_weights(&self) -> &[f32] {
        &self.weights
    }

    /// Runs one deterministic forward pass on `gradient`, `history`, `pinned`, and `graph`.
    #[must_use]
    pub fn forward(
        &self,
        gradient: &[Vec3],
        history: &NedoHistory,
        pinned: &[bool],
        graph: &MeshGraph,
    ) -> NedoStep {
        let n = gradient.len();
        let n_comp = graph.num_components();
        assert_eq!(pinned.len(), n, "pinned length must match vertex count");
        assert_eq!(history.last_gradient.len(), n, "last_gradient length mismatch");
        assert_eq!(history.last_update.len(), n, "last_update length mismatch");
        assert_eq!(history.log_scale.len(), n_comp, "log_scale length must match component count");
        assert_eq!(graph.component_ids.len(), n, "graph component_ids mismatch");

        // 1. Masked raw gradient & per-component RMS normalization (`node_features`).
        let mut raw_grad = vec![Vec3::ZERO; n];
        for i in 0..n {
            raw_grad[i] = if pinned[i] { Vec3::ZERO } else { gradient[i] };
        }
        let grad_rms = component_free_rms(&raw_grad, pinned, &graph.component_ids, n_comp);
        let mut features = vec![0.0f64; n * NEDO_IN_FEATURES];
        for i in 0..n {
            let cid = graph.component_ids[i] as usize;
            let rms = grad_rms[cid];
            let ls = history.log_scale[cid];
            let us = [
                f64::from(ls.x).exp().max(F32_TINY),
                f64::from(ls.y).exp().max(F32_TINY),
                f64::from(ls.z).exp().max(F32_TINY),
            ];
            let lg = if pinned[i] { Vec3::ZERO } else { history.last_gradient[i] };
            let lu = if pinned[i] { Vec3::ZERO } else { history.last_update[i] };
            let base = i * NEDO_IN_FEATURES;
            features[base] = soft_clip(f64::from(raw_grad[i].x) / rms);
            features[base + 1] = soft_clip(f64::from(raw_grad[i].y) / rms);
            features[base + 2] = soft_clip(f64::from(raw_grad[i].z) / rms);
            features[base + 3] = soft_clip(f64::from(lg.x) / rms);
            features[base + 4] = soft_clip(f64::from(lg.y) / rms);
            features[base + 5] = soft_clip(f64::from(lg.z) / rms);
            features[base + 6] = soft_clip(f64::from(lu.x) / us[0]);
            features[base + 7] = soft_clip(f64::from(lu.y) / us[1]);
            features[base + 8] = soft_clip(f64::from(lu.z) / us[2]);
        }

        // 2. Encode features -> MeanGraphBlock -> output LayerNorm.
        let w = NEDO_WIDTH;
        let mlp = 4 * w;
        let mut h = vec![0.0f64; n * w];
        let mut tmp_w = vec![0.0f64; n * w];
        let mut tmp_w2 = vec![0.0f64; n * w];
        let mut tmp_mlp = vec![0.0f64; n * mlp];

        self.linear_rows(&features, n, (OFFSETS.enc0_w, OFFSETS.enc0_b, w, NEDO_IN_FEATURES), &mut tmp_w);
        for v in &mut tmp_w {
            *v = silu(*v);
        }
        self.linear_rows(&tmp_w, n, (OFFSETS.enc1_w, OFFSETS.enc1_b, w, w), &mut h);

        // MeanGraphBlock: x += projection(neighbor_mean(norm1(x)))
        self.layer_norm_rows(&h, n, w, OFFSETS.b_ln1_w, OFFSETS.b_ln1_b, &mut tmp_w);
        graph.neighbor_mean(&tmp_w, w, &mut tmp_w2);
        self.linear_rows(&tmp_w2, n, (OFFSETS.b_proj_w, OFFSETS.b_proj_b, w, w), &mut tmp_w);
        for i in 0..h.len() {
            h[i] += tmp_w[i];
        }

        // MeanGraphBlock: x += mlp(norm2(x))
        self.layer_norm_rows(&h, n, w, OFFSETS.b_ln2_w, OFFSETS.b_ln2_b, &mut tmp_w);
        self.linear_rows(&tmp_w, n, (OFFSETS.b_mlp0_w, OFFSETS.b_mlp0_b, mlp, w), &mut tmp_mlp);
        for v in &mut tmp_mlp {
            *v = gelu_exact(*v);
        }
        self.linear_rows(&tmp_mlp, n, (OFFSETS.b_mlp1_w, OFFSETS.b_mlp1_b, w, mlp), &mut tmp_w);
        for i in 0..h.len() {
            h[i] += tmp_w[i];
        }

        // Output norm.
        self.layer_norm_rows(&h, n, w, OFFSETS.out_ln_w, OFFSETS.out_ln_b, &mut tmp_w);

        // 3. Direction head: tanh(Linear(SiLU(Linear(norm_h)))).
        self.linear_rows(&tmp_w, n, (OFFSETS.dir0_w, OFFSETS.dir0_b, w, w), &mut tmp_w2);
        for v in &mut tmp_w2 {
            *v = silu(*v);
        }
        let mut dir_raw = vec![0.0f64; n * 3];
        self.linear_rows(&tmp_w2, n, (OFFSETS.dir1_w, OFFSETS.dir1_b, 3, w), &mut dir_raw);
        let mut directions = Vec::with_capacity(n);
        for i in 0..n {
            directions.push(Vec3::new(
                dir_raw[i * 3].tanh() as f32,
                dir_raw[i * 3 + 1].tanh() as f32,
                dir_raw[i * 3 + 2].tanh() as f32,
            ));
        }

        // 4. Scale head on per-component mean-pooled hidden features.
        let mut pooled = vec![0.0f64; n_comp * w];
        for i in 0..n {
            let cid = graph.component_ids[i] as usize;
            let src = &tmp_w[i * w..(i + 1) * w];
            let dst = &mut pooled[cid * w..(cid + 1) * w];
            for c in 0..w {
                dst[c] += src[c];
            }
        }
        for cid in 0..n_comp {
            let len = f64::from(graph.component_lengths[cid].max(1));
            for c in 0..w {
                pooled[cid * w + c] /= len;
            }
        }
        let mut scl_h = vec![0.0f64; n_comp * w];
        self.linear_rows(&pooled, n_comp, (OFFSETS.scl0_w, OFFSETS.scl0_b, w, w), &mut scl_h);
        for v in &mut scl_h {
            *v = silu(*v);
        }
        let mut scl_raw = vec![0.0f64; n_comp * 3];
        self.linear_rows(&scl_h, n_comp, (OFFSETS.scl1_w, OFFSETS.scl1_b, 3, w), &mut scl_raw);

        let mut new_log_scale = Vec::with_capacity(n_comp);
        let mut alpha = Vec::with_capacity(n_comp);
        for cid in 0..n_comp {
            let prev = history.log_scale[cid];
            let ctrl = [
                2.0 * (scl_raw[cid * 3] / 2.0).tanh() - 1.0,
                2.0 * (scl_raw[cid * 3 + 1] / 2.0).tanh() - 1.0,
                2.0 * (scl_raw[cid * 3 + 2] / 2.0).tanh() - 1.0,
            ];
            let ls = Vec3::new(
                (prev.x + ctrl[0] as f32).max(MIN_LOG_SCALE),
                (prev.y + ctrl[1] as f32).max(MIN_LOG_SCALE),
                (prev.z + ctrl[2] as f32).max(MIN_LOG_SCALE),
            );
            new_log_scale.push(ls);
            let mean_log = (ls.x + ls.y + ls.z) / 3.0;
            alpha.push(mean_log.exp());
        }

        // 5. Final per-vertex move = exp(log_scale[comp]) * direction.
        let mut moves = Vec::with_capacity(n);
        for i in 0..n {
            let ls = new_log_scale[graph.component_ids[i] as usize];
            let s = Vec3::new(ls.x.exp(), ls.y.exp(), ls.z.exp());
            moves.push(s * directions[i]);
        }

        NedoStep {
            moves: moves.clone(),
            directions,
            alpha,
            history: NedoHistory {
                last_gradient: raw_grad,
                last_update: moves,
                log_scale: new_log_scale,
            },
        }
    }

    fn linear_rows(
        &self,
        input: &[f64],
        rows: usize,
        (w_off, b_off, out_d, in_d): (usize, usize, usize, usize),
        out: &mut [f64],
    ) {
        let wt = &self.weights[w_off..w_off + out_d * in_d];
        let bs = &self.weights[b_off..b_off + out_d];
        for r in 0..rows {
            let x = &input[r * in_d..(r + 1) * in_d];
            let y = &mut out[r * out_d..(r + 1) * out_d];
            for o in 0..out_d {
                let wr = &wt[o * in_d..(o + 1) * in_d];
                let mut acc = f64::from(bs[o]);
                for c in 0..in_d {
                    acc += f64::from(wr[c]) * x[c];
                }
                y[o] = acc;
            }
        }
    }

    fn layer_norm_rows(
        &self,
        input: &[f64],
        rows: usize,
        width: usize,
        w_off: usize,
        b_off: usize,
        out: &mut [f64],
    ) {
        let gamma = &self.weights[w_off..w_off + width];
        let beta = &self.weights[b_off..b_off + width];
        let inv_w = 1.0 / width as f64;
        for r in 0..rows {
            let x = &input[r * width..(r + 1) * width];
            let y = &mut out[r * width..(r + 1) * width];
            let mean: f64 = x.iter().sum::<f64>() * inv_w;
            let var: f64 = x.iter().map(|&v| (v - mean) * (v - mean)).sum::<f64>() * inv_w;
            let inv_std = 1.0 / (var + LN_EPS).sqrt();
            for c in 0..width {
                y[c] = (x[c] - mean) * inv_std * f64::from(gamma[c]) + f64::from(beta[c]);
            }
        }
    }
}

fn component_free_rms(
    raw_grad: &[Vec3],
    pinned: &[bool],
    component_ids: &[u32],
    num_components: usize,
) -> Vec<f64> {
    let mut peak = vec![0.0f64; num_components];
    let mut free_count = vec![0u64; num_components];
    for (i, &g) in raw_grad.iter().enumerate() {
        let cid = component_ids[i] as usize;
        let m = f64::from(g.x.abs().max(g.y.abs()).max(g.z.abs()));
        if m > peak[cid] {
            peak[cid] = m;
        }
        if !pinned[i] {
            free_count[cid] += 1;
        }
    }
    let mut sq_sum = vec![0.0f64; num_components];
    for (i, &g) in raw_grad.iter().enumerate() {
        let cid = component_ids[i] as usize;
        let p = if peak[cid] > 0.0 { peak[cid] } else { 1.0 };
        let sx = f64::from(g.x) / p;
        let sy = f64::from(g.y) / p;
        let sz = f64::from(g.z) / p;
        sq_sum[cid] += sx * sx + sy * sy + sz * sz;
    }
    (0..num_components)
        .map(|cid| {
            let count = (free_count[cid] * 3).max(1) as f64;
            let mean_sq = (sq_sum[cid] / count).max(F32_TINY);
            (peak[cid] * mean_sq.sqrt()).max(F32_TINY)
        })
        .collect()
}

#[inline]
fn soft_clip(v: f64) -> f64 {
    10.0 * (v / 10.0).tanh()
}

#[inline]
fn silu(x: f64) -> f64 {
    x / (1.0 + (-x).exp())
}

/// Exact `erf` approximation (Abramowitz & Stegun 7.1.26, max abs error `< 1.5e-7`).
#[inline]
fn erf_approx(x: f64) -> f64 {
    let sign = if x < 0.0 { -1.0 } else { 1.0 };
    let ax = x.abs();
    let t = 1.0 / (1.0 + 0.3275911 * ax);
    let poly = (((((1.061405429 * t - 1.453152027) * t) + 1.421413741) * t - 0.284496736) * t
        + 0.254829592)
        * t;
    sign * (1.0 - poly * (-ax * ax).exp())
}

#[inline]
fn gelu_exact(x: f64) -> f64 {
    0.5 * x * (1.0 + erf_approx(x * std::f64::consts::FRAC_1_SQRT_2))
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::solver::Fabric;
    use crate::{Panel, sew};
    use bevy_math::Vec2;

    fn sheet(w: f32, h: f32, edge: f32) -> crate::Sewn {
        let mut p = Panel::default();
        p.go(
            true,
            &[
                Vec2::new(0.0, 0.0),
                Vec2::new(w, 0.0),
                Vec2::new(w, h),
                Vec2::new(0.0, h),
            ],
        );
        let mut s = sew(&p, &Panel::default(), edge, 0.0, &|_| 0.0);
        s.edge.iter_mut().for_each(|e| *e = [1.0; 4]);
        s
    }

    fn deform_cloth(cloth: &mut Cloth, amp: f32, stretch_x: f32, stretch_y: f32) {
        for (i, p) in cloth.at.iter_mut().enumerate() {
            let phase = i as f32 * 0.73;
            p.x *= stretch_x;
            p.y *= stretch_y;
            p.x += amp * (phase * 1.1).sin();
            p.y += amp * (phase * 0.9).cos();
            p.z += amp * 2.0 * (phase * 1.7 + p.x * 15.0).sin();
        }
    }

    fn check_fd_gradient(fabric: &Fabric, stretch_x: f32, stretch_y: f32, set_crease: f32, pin_top: bool) {
        let g = sheet(0.18, 0.18, 0.06);
        let mut cloth = Cloth::new();
        cloth.wear(&g, fabric);
        if pin_top {
            let top = cloth.at.iter().map(|p| p.y).fold(f32::MIN, f32::max);
            for (i, p) in cloth.at.iter().enumerate() {
                if p.y > top - 1e-4 {
                    cloth.light[i] = 0.0;
                }
            }
        }
        // Perturb well away from l == 1.0 so stretch_x/y do not straddle the buckling kink.
        deform_cloth(&mut cloth, 0.008, stretch_x, stretch_y);
        for (i, v) in cloth.speed.iter_mut().enumerate() {
            *v = Vec3::new(0.1 * (i as f32).sin(), -0.2, 0.05 * (i as f32).cos());
        }
        if set_crease != 0.0 {
            cloth.crumple(&g, 0, set_crease, 7);
        }

        let h = 1.0 / 300.0;
        let y_pred = predicted_positions(&cloth, h);
        let normals = hinge_normals(&cloth, &cloth.at);

        let mut x_d: Vec<DVec3> = cloth.at.iter().copied().map(Vec3::as_dvec3).collect();
        let y_d: Vec<DVec3> = y_pred.iter().copied().map(Vec3::as_dvec3).collect();
        let n_d: Vec<DVec3> = normals.iter().copied().map(Vec3::as_dvec3).collect();
        let mut grad = vec![DVec3::ZERO; x_d.len()];
        let mut scratch = vec![DVec3::ZERO; x_d.len()];

        let terms = energy_and_grad_f64(&cloth, &x_d, &y_d, f64::from(h), &n_d, &mut grad);
        assert!(terms.total().is_finite() && terms.total() > 0.0);

        // Also confirm Vec3 wrapper agrees closely with f64 accumulation.
        let mut grad_v3 = vec![Vec3::ZERO; x_d.len()];
        let terms_v3 = energy_and_grad(&cloth, &cloth.at, &y_pred, h, &normals, &mut grad_v3);
        assert!((terms_v3.total() - terms.total()).abs() <= 1e-12 * terms.total().max(1.0));

        let eps = 1.0e-6;
        let mut max_rel = 0.0f64;
        for i in 0..x_d.len() {
            if cloth.light[i] <= 0.0 {
                assert_eq!(grad[i], DVec3::ZERO, "pinned vertex {i} must have zero gradient");
                continue;
            }
            for axis in 0..3 {
                let orig = x_d[i][axis];
                x_d[i][axis] = orig + eps;
                let e_plus = energy_and_grad_f64(&cloth, &x_d, &y_d, f64::from(h), &n_d, &mut scratch).total();
                x_d[i][axis] = orig - eps;
                let e_minus = energy_and_grad_f64(&cloth, &x_d, &y_d, f64::from(h), &n_d, &mut scratch).total();
                x_d[i][axis] = orig;

                let fd = (e_plus - e_minus) / (2.0 * eps);
                let an = grad[i][axis];
                let denom = an.abs().max(fd.abs()).max(1.0e-6);
                let rel = (an - fd).abs() / denom;
                if rel > max_rel {
                    max_rel = rel;
                }
            }
        }
        eprintln!(
            "FD check fabric={:?} stretch=({stretch_x},{stretch_y}) crease={set_crease} pin={pin_top} max_rel={max_rel:.3e}",
            fabric.pull
        );
        assert!(
            max_rel < 1.0e-5,
            "FD gradient relative error {max_rel:.3e} exceeded 1e-5 (stretch=({stretch_x},{stretch_y}), crease={set_crease})"
        );
    }

    #[test]
    fn energy_gradients_match_central_finite_differences() {
        // Tension (>1.0) across anisotropic fabrics + pinned boundary.
        check_fd_gradient(&Fabric::JERSEY, 1.08, 1.12, 0.0, true);
        check_fd_gradient(&Fabric::STRETCH_DENIM, 1.05, 1.09, 0.0, true);
        // Compression (<1.0, exercises Savile's 3x buckling softness branch).
        check_fd_gradient(&Fabric::JERSEY, 0.90, 0.92, 0.0, false);
        // Linen with non-zero plastic crease `set != 0` along frozen step normal.
        check_fd_gradient(&Fabric::LINEN, 1.06, 1.07, 0.012, true);
    }

    #[test]
    fn nedo_net_has_exact_param_count_and_deterministic_forward() {
        assert_eq!(OFFSETS.total, NEDO_PARAM_COUNT);
        assert_eq!(NEDO_PARAM_COUNT, 113_574);

        let net = NedoNet::new_deterministic(42);
        assert_eq!(net.param_count(), 113_574);
        assert!(NedoNet::from_flat_weights(vec![0.0; 100]).is_err());
        assert!(NedoNet::from_flat_weights(net.as_flat_weights().to_vec()).is_ok());

        let g1 = sheet(0.12, 0.12, 0.06);
        let g2 = sheet(0.12, 0.12, 0.06);
        let mut cloth = Cloth::new();
        cloth.wear(&g1, &Fabric::JERSEY);
        let second = cloth.wear(&g2, &Fabric::LINEN);
        for p in &mut cloth.at[second..] {
            p.x += 0.5;
        }
        let graph = MeshGraph::from_cloth(&cloth);
        assert_eq!(graph.num_components(), 2);

        let n = cloth.at.len();
        let mut pinned = vec![false; n];
        pinned[0] = true;
        let grad: Vec<Vec3> = (0..n)
            .map(|i| Vec3::new((i as f32 * 0.3).sin(), (i as f32 * 0.5).cos(), (i as f32 * 0.7).sin()))
            .collect();
        let hist = NedoHistory::zeros(n, graph.num_components(), DEFAULT_INITIAL_SCALE);

        // Default init zeroes direction_head[-1] and sets scale_head[-1] bias = ln(3) => ctrl = 0.
        let s0 = net.forward(&grad, &hist, &pinned, &graph);
        assert_eq!(s0.moves.len(), n);
        assert_eq!(s0.alpha.len(), 2);
        for &m in &s0.moves {
            assert_eq!(m, Vec3::ZERO);
        }
        for &a in &s0.alpha {
            assert!((a - DEFAULT_INITIAL_SCALE).abs() < 1e-8, "expected initial alpha {DEFAULT_INITIAL_SCALE}, got {a}");
        }
        assert_eq!(s0.history.last_gradient[0], Vec3::ZERO);

        // Perturb final direction head -> deterministic, finite, non-zero moves & unchanged across calls.
        let mut weights = net.as_flat_weights().to_vec();
        weights[OFFSETS.dir1_b] = 0.25;
        weights[OFFSETS.dir1_b + 1] = -0.15;
        weights[OFFSETS.dir1_b + 2] = 0.1;
        let net2 = NedoNet::from_flat_weights(weights).unwrap();
        let s1 = net2.forward(&grad, &hist, &pinned, &graph);
        let s2 = net2.forward(&grad, &hist, &pinned, &graph);
        assert_eq!(s1, s2);
        assert!(s1.moves.iter().all(|m| m.is_finite() && m.length() > 0.0));
        assert!(s1.alpha.iter().all(|a| a.is_finite() && *a > 0.0));

        // Zero-gradient round remains finite (no div-by-zero / NaN).
        let zero_grad = vec![Vec3::ZERO; n];
        let s_zero = net2.forward(&zero_grad, &hist, &pinned, &graph);
        assert!(s_zero.moves.iter().all(|m| m.is_finite()));
        assert!(s_zero.alpha.iter().all(|a| a.is_finite() && *a > 0.0));
    }
}
