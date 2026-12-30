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

use crate::near::{Tree, between_edges, on_triangle};
use crate::solver::{Body, Cloth, Hinge, Weave, Whole};
use bevy_math::{DVec3, Vec3};

/// Hidden width of NeDO's published single-block graph optimizer.
pub const NEDO_WIDTH: usize = 96;
/// Number of input channels per vertex (`[g, last_g, last_dx]`, each 3D).
pub const NEDO_IN_FEATURES: usize = 9;
/// Number of output channels per vertex (3D displacement direction / scale).
pub const NEDO_OUT_FEATURES: usize = 3;
/// Number of `MeanGraphBlock` layers in `LearnedOptimizer(width=96, depth=1)`.
pub const NEDO_DEPTH: usize = 1;
/// Exact parameter count of `LearnedOptimizer(width=96, depth=1)`.
pub const NEDO_PARAM_COUNT: usize = 113_574;
/// Binary weight file magic header (`NEDO0001`, 8 bytes).
pub const NEDO_WEIGHTS_MAGIC: [u8; 8] = *b"NEDO0001";
/// Binary weight file format version.
pub const NEDO_WEIGHTS_VERSION: u32 = 1;
/// Fixed header size of the `NEDO0001` binary weight codec (bytes).
pub const NEDO_HEADER_BYTES: usize = 32;
/// Exact serialized byte length of a `NEDO0001` weight file (`32 + 113_574 * 4`).
pub const NEDO_WEIGHTS_BYTES: usize = NEDO_HEADER_BYTES + NEDO_PARAM_COUNT * 4;
/// Floor applied to per-component log step scale (`nedo/nn/network.py`).
pub const MIN_LOG_SCALE: f32 = -20.0;
/// Default initial per-axis step scale (`nedo/nn/network.py`).
pub const DEFAULT_INITIAL_SCALE: f32 = 1.0e-4;
/// PyTorch `nn.LayerNorm` default epsilon (`f32` hot path).
const LN_EPS_F32: f32 = 1.0e-5;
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

/// Updates each hinge's permanent plastic crease `set` once per completed step
/// using Savile's yield rule (`Cloth::bend`).
pub fn update_hinge_creases(cloth: &mut Cloth, x: &[Vec3], h: f32) {
    assert_eq!(x.len(), cloth.at.len(), "x length must match cloth vertex count");
    for g in cloth.hinge_elements_mut() {
        let [a, b, c, d] = g.ids.map(|i| x[i as usize]);
        let off = a * g.k[0] + b * g.k[1] + c * g.k[2] + d * g.k[3];
        let up = ((b - a).cross(c - a) + (d - a).cross(b - a)).normalize_or_zero();
        let bent = off.dot(up);
        let most = g.crease[0] * g.area / 3.0;
        if (bent - g.set).abs() > most {
            let go = (bent - g.set) - most.copysign(bent - g.set);
            let (set, share) = (g.set + go * (h * 6.0), g.crease[1] * bent.abs());
            g.set = if set.abs() > g.set.abs() {
                set.clamp(-share.max(g.set.abs()), share.max(g.set.abs()))
            } else {
                set
            };
        }
    }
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

/// Parameters for asymmetric body-wins Divide-and-Truncate (DAT).
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct DatConfig {
    /// Conservative truncation factor in `(0, 1]` applied to separating-plane hit fractions.
    pub gamma: f64,
    /// Extra skin clearance added on top of `cloth.thicknesses()[i]` (metres).
    pub body_margin: f64,
    /// Broadphase inflation margin for cloth-cloth swept AABB queries (metres).
    pub cloth_broadphase_margin: f64,
    /// Maximum push-out distance when a moving body overtakes a cloth vertex (metres).
    pub max_body_push: f64,
}

impl Default for DatConfig {
    fn default() -> Self {
        Self {
            gamma: 0.9,
            body_margin: 0.0015,
            cloth_broadphase_margin: 0.002,
            max_body_push: 0.05,
        }
    }
}

/// Summary counters returned by [`apply_body_wins_and_cloth_dat`].
#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub struct DatStats {
    pub body_clamped: usize,
    pub body_pushed: usize,
    pub cloth_clamped: usize,
    pub min_cloth_step_frac: f64,
}

/// Summary metrics returned by [`nedo_step`] and [`nedo_step_descent`].
#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub struct NedoStepReport {
    pub initial_energy: f64,
    pub final_energy: f64,
    pub rounds: usize,
    pub body_clamped: usize,
    pub body_pushed: usize,
    pub cloth_clamped: usize,
    pub min_cloth_step_frac: f64,
}

const SEP_SMALL_LEN_EPS: f64 = 1.0e-12;
const SEP_BASE_EPS: f64 = 1.0e-7;
const SEP_F64_ULP_FACTOR: f64 = 64.0;

#[derive(Clone, Copy, Debug)]
struct SepPlane {
    normal: DVec3,
    support_neg: DVec3,
    gap: f64,
}

#[derive(Clone, Copy, Debug)]
struct SweptTri {
    a0: DVec3,
    b0: DVec3,
    c0: DVec3,
    a1: DVec3,
    b1: DVec3,
    c1: DVec3,
}

#[inline]
fn separation_eps(scale: f64) -> f64 {
    SEP_BASE_EPS.max(SEP_F64_ULP_FACTOR * f64::EPSILON * scale.max(1.0))
}

#[inline]
fn pair_eps(a: DVec3, b: DVec3, c: DVec3, d: DVec3) -> f64 {
    let s1 = a.abs().max_element().max(b.abs().max_element());
    let s2 = c.abs().max_element().max(d.abs().max_element());
    separation_eps(s1.max(s2))
}

fn certify_separator(raw_n: DVec3, pos: &[DVec3], neg: &[DVec3]) -> Option<SepPlane> {
    let len = raw_n.length();
    if len <= SEP_SMALL_LEN_EPS || !len.is_finite() {
        return None;
    }
    let n = raw_n / len;
    let origin = neg[0];
    let mut pos_min = f64::INFINITY;
    for &p in pos {
        pos_min = pos_min.min(n.dot(p - origin));
    }
    let mut neg_max = 0.0f64;
    let mut support_neg = origin;
    for &q in neg.iter().skip(1) {
        let proj = n.dot(q - origin);
        if proj > neg_max {
            neg_max = proj;
            support_neg = q;
        }
    }
    let gap = pos_min - neg_max;
    (gap > 0.0).then_some(SepPlane {
        normal: n,
        support_neg,
        gap,
    })
}

fn certify_unoriented(axis: DVec3, pos: &[DVec3], neg: &[DVec3]) -> Option<SepPlane> {
    certify_separator(axis, pos, neg).or_else(|| certify_separator(-axis, pos, neg))
}

fn feature_cross(u: DVec3, v: DVec3) -> DVec3 {
    let u2 = u.length_squared();
    let v2 = v.length_squared();
    if u2 <= SEP_SMALL_LEN_EPS * SEP_SMALL_LEN_EPS || v2 <= SEP_SMALL_LEN_EPS * SEP_SMALL_LEN_EPS {
        return DVec3::ZERO;
    }
    let c = u.cross(v);
    let c2 = c.length_squared();
    if c2 <= 1.0e-12 * u2 * v2 {
        DVec3::ZERO
    } else {
        c / c2.sqrt()
    }
}

fn closest_on_segment(p: DVec3, a: DVec3, b: DVec3) -> DVec3 {
    let d = b - a;
    let d2 = d.length_squared();
    if d2 <= SEP_SMALL_LEN_EPS * SEP_SMALL_LEN_EPS {
        return a;
    }
    let t = (p - a).dot(d) / d2;
    a + d * t.clamp(0.0, 1.0)
}

fn vt_separator(v: DVec3, tri: [DVec3; 3], eps: f64) -> Option<SepPlane> {
    let pos = [v];
    let (w, diff) = on_triangle(v.as_vec3(), tri[0].as_vec3(), tri[1].as_vec3(), tri[2].as_vec3());
    let _ = w;
    let mut best = certify_unoriented(diff.as_dvec3(), &pos, &tri);
    if let Some(s) = best
        && s.gap >= 2.0 * eps
    {
        return best;
    }
    let face_n = feature_cross(tri[1] - tri[0], tri[2] - tri[0]);
    let axes = [
        face_n,
        face_n.cross(tri[1] - tri[0]),
        face_n.cross(tri[2] - tri[0]),
        face_n.cross(tri[2] - tri[1]),
    ];
    for axis in axes {
        if let Some(cand) = certify_unoriented(axis, &pos, &tri)
            && best.is_none_or(|b| cand.gap > b.gap)
        {
            best = Some(cand);
        }
    }
    best
}

fn ee_separator(ea: [DVec3; 2], eb: [DVec3; 2], eps: f64) -> Option<SepPlane> {
    let (_s, _t, diff) = between_edges(
        ea[0].as_vec3(),
        ea[1].as_vec3(),
        eb[0].as_vec3(),
        eb[1].as_vec3(),
    );
    let axis0 = diff.as_dvec3();
    let mut best = certify_unoriented(axis0, &ea, &eb);
    if let Some(s) = best
        && s.gap >= 2.0 * eps
    {
        return best;
    }
    let da = ea[1] - ea[0];
    let db = eb[1] - eb[0];
    let da2 = da.length_squared();
    let db2 = db.length_squared();
    let proj_a = if da2 > SEP_SMALL_LEN_EPS * SEP_SMALL_LEN_EPS {
        axis0 - da * (axis0.dot(da) / da2)
    } else {
        DVec3::ZERO
    };
    let proj_b = if db2 > SEP_SMALL_LEN_EPS * SEP_SMALL_LEN_EPS {
        axis0 - db * (axis0.dot(db) / db2)
    } else {
        DVec3::ZERO
    };
    let axes = [
        feature_cross(db, da),
        ea[0] - closest_on_segment(ea[0], eb[0], eb[1]),
        ea[1] - closest_on_segment(ea[1], eb[0], eb[1]),
        closest_on_segment(eb[0], ea[0], ea[1]) - eb[0],
        closest_on_segment(eb[1], ea[0], ea[1]) - eb[1],
        proj_a,
        proj_b,
    ];
    for axis in axes {
        if let Some(cand) = certify_unoriented(axis, &ea, &eb)
            && best.is_none_or(|b| cand.gap > b.gap)
        {
            best = Some(cand);
        }
    }
    best
}

/// Computes the Newton DAT dividing plane `(point, ratio)` separating `+n` and `-n` features.
fn division_plane(
    sep: SepPlane,
    pos_approach: f64,
    neg_approach: f64,
    eps: f64,
) -> DVec3 {
    let mut ratio = 0.5;
    if sep.gap >= 2.0 * eps {
        let total = pos_approach + neg_approach;
        if total > 0.0 {
            ratio = neg_approach / total;
        }
        let lo = 0.05_f64.max(eps / sep.gap).min(0.5);
        ratio = ratio.clamp(lo, 1.0 - lo);
    }
    sep.support_neg + sep.normal * (ratio * sep.gap)
}

/// Conservative step fraction in `[0, 1]` before `v + t * dv` crosses `(n, plane_pt)`.
fn plane_truncation_t(v: DVec3, dv: DVec3, n: DVec3, plane_pt: DVec3, gamma: f64) -> f64 {
    let s0 = n.dot(v - plane_pt);
    let s1 = s0 + n.dot(dv);
    if s0 < 0.0 {
        return if s1 >= s0 { 1.0 } else { 0.0 };
    }
    if s1 >= 0.0 {
        return 1.0;
    }
    (s0 / (s0 - s1) * gamma).clamp(0.0, 1.0)
}

/// Exact-in-practice continuous collision time of a moving vertex against a moving triangle.
///
/// Brackets sign changes of the signed tetrahedron volume `vol(t)` over `[0, 1]` and refines
/// with bisection; verifies triangle containment with small grazing tolerance at the root.
fn swept_vertex_moving_tri_toi(p0: DVec3, p1: DVec3, tri: SweptTri) -> Option<f64> {
    let eval_vol = |t: f64| -> f64 {
        let p = p0.lerp(p1, t);
        let a = tri.a0.lerp(tri.a1, t);
        let b = tri.b0.lerp(tri.b1, t);
        let c = tri.c0.lerp(tri.c1, t);
        (p - a).dot((b - a).cross(c - a))
    };
    let inside_at = |t: f64| -> bool {
        let p = p0.lerp(p1, t);
        let a = tri.a0.lerp(tri.a1, t);
        let b = tri.b0.lerp(tri.b1, t);
        let c = tri.c0.lerp(tri.c1, t);
        let ab = b - a;
        let ac = c - a;
        let n = ab.cross(ac);
        let n2 = n.length_squared();
        if n2 <= 1.0e-20 {
            return false;
        }
        let ap = p - a;
        let inv = 1.0 / n2;
        let u = ap.cross(ac).dot(n) * inv;
        let v = ab.cross(ap).dot(n) * inv;
        let tol = 1.0e-3;
        u >= -tol && v >= -tol && (u + v) <= 1.0 + tol
    };

    const SAMPLES: usize = 8;
    let mut t_prev = 0.0;
    let mut v_prev = eval_vol(0.0);
    if v_prev.abs() <= 1.0e-14 && inside_at(0.0) {
        return Some(0.0);
    }
    for s in 1..=SAMPLES {
        let t_cur = s as f64 / SAMPLES as f64;
        let v_cur = eval_vol(t_cur);
        if (v_prev > 0.0 && v_cur <= 0.0) || (v_prev < 0.0 && v_cur >= 0.0) {
            let (mut lo, mut hi, mut vlo) = (t_prev, t_cur, v_prev);
            for _ in 0..18 {
                let mid = 0.5 * (lo + hi);
                let vm = eval_vol(mid);
                if (vlo > 0.0 && vm <= 0.0) || (vlo < 0.0 && vm >= 0.0) {
                    hi = mid;
                } else {
                    lo = mid;
                    vlo = vm;
                }
            }
            let t_hit = 0.5 * (lo + hi);
            if inside_at(t_hit) {
                return Some(t_hit);
            }
        }
        t_prev = t_cur;
        v_prev = v_cur;
    }
    None
}

fn swept_bounds(pts: &[Vec3], disp: &[Vec3], pad: f32) -> (Vec3, Vec3) {
    let mut lo = Vec3::MAX;
    let mut hi = Vec3::MIN;
    for (&p, &d) in pts.iter().zip(disp) {
        let q = p + d;
        lo = lo.min(p.min(q));
        hi = hi.max(p.max(q));
    }
    (lo - pad, hi + pad)
}

/// Prebuilt BVH trees for a kinematic [`Body`] step (`from -> to`).
struct BodyTrees {
    swept: Tree,
    end: Tree,
}

impl BodyTrees {
    fn build(body: &Body) -> Option<Self> {
        if body.tris.is_empty() || body.from.is_empty() || body.from.len() != body.to.len() {
            return None;
        }
        let swept = Tree::new(body.tris.len(), |t| {
            let ids = body.tris[t as usize];
            let p0 = ids.map(|i| body.from[i as usize]);
            let d = ids.map(|i| body.to[i as usize] - body.from[i as usize]);
            swept_bounds(&p0, &d, 0.0)
        });
        let end = Tree::new(body.tris.len(), |t| {
            let ids = body.tris[t as usize];
            let p1 = ids.map(|i| body.to[i as usize]);
            let lo = p1[0].min(p1[1]).min(p1[2]);
            let hi = p1[0].max(p1[1]).max(p1[2]);
            (lo, hi)
        });
        Some(Self { swept, end })
    }
}

/// Asymmetric **body-wins** Divide-and-Truncate (DAT):
/// 1. Body motion `body.from -> body.to` is strictly kinematic and **never** modified.
/// 2. Cloth moves passing through a moving body triangle are truncated by swept CCD TOI,
///    and vertices overtaken by the advancing skin are pushed onto the outside of `body.to`.
/// 3. Resulting cloth displacements are then truncated by certified cloth-cloth VT/EE
///    separating planes so no cloth-cloth crossings are introduced.
pub fn apply_body_wins_and_cloth_dat(
    cloth: &Cloth,
    body: &Body,
    x: &[Vec3],
    dx: &mut [Vec3],
    cfg: DatConfig,
) -> DatStats {
    let trees = BodyTrees::build(body);
    apply_body_wins_and_cloth_dat_with_trees(cloth, body, trees.as_ref(), x, dx, cfg)
}

fn apply_body_wins_and_cloth_dat_with_trees(
    cloth: &Cloth,
    body: &Body,
    trees: Option<&BodyTrees>,
    x: &[Vec3],
    dx: &mut [Vec3],
    cfg: DatConfig,
) -> DatStats {
    let n = cloth.at.len();
    assert_eq!(x.len(), n);
    assert_eq!(dx.len(), n);
    let mut stats = DatStats {
        min_cloth_step_frac: 1.0,
        ..DatStats::default()
    };
    let thick = cloth.thicknesses();
    let gamma = cfg.gamma.clamp(0.05, 1.0);

    // Phase 1: Kinematic body-wins swept CCD + overtaken-vertex surface push-out.
    if let Some(body_trees) = trees {
        let body_tree = &body_trees.swept;
        let end_tree = &body_trees.end;

        for i in 0..n {
            if cloth.light[i] <= 0.0 {
                dx[i] = Vec3::ZERO;
                continue;
            }
            let p0 = x[i];
            let p1 = p0 + dx[i];
            let min_dist = f64::from(thick[i]) + cfg.body_margin;
            let pad = min_dist as f32 + 0.002;
            let lo = p0.min(p1) - pad;
            let hi = p0.max(p1) + pad;

            let mut best_t = 1.0f64;
            body_tree.touching(lo, hi, |t| {
                let ids = body.tris[t as usize];
                let st = SweptTri {
                    a0: body.from[ids[0] as usize].as_dvec3(),
                    b0: body.from[ids[1] as usize].as_dvec3(),
                    c0: body.from[ids[2] as usize].as_dvec3(),
                    a1: body.to[ids[0] as usize].as_dvec3(),
                    b1: body.to[ids[1] as usize].as_dvec3(),
                    c1: body.to[ids[2] as usize].as_dvec3(),
                };
                if let Some(t_hit) = swept_vertex_moving_tri_toi(p0.as_dvec3(), p1.as_dvec3(), st) {
                    let t_safe = (t_hit * gamma).clamp(0.0, 1.0);
                    if t_safe < best_t {
                        best_t = t_safe;
                    }
                }
            });
            if best_t < 1.0 {
                dx[i] *= best_t as f32;
                stats.body_clamped += 1;
            }

            // If the kinematic body still overtook `p0 + dx[i]` at `body.to`, push cloth out along skin normal.
            let cand = p0 + dx[i];
            let reach = (cfg.max_body_push + min_dist) as f32;
            let mut closest_tri: Option<(u32, Vec3, Vec3, f64)> = None;
            end_tree.nearest(cand, reach, |t| {
                let ids = body.tris[t as usize];
                let q = ids.map(|j| body.to[j as usize]);
                let (_w, diff) = on_triangle(cand, q[0], q[1], q[2]);
                let dist = diff.length();
                let n_to = (q[1] - q[0]).cross(q[2] - q[0]).normalize_or_zero();
                let p_from_q = ids.map(|j| body.from[j as usize]);
                let n_from = (p_from_q[1] - p_from_q[0]).cross(p_from_q[2] - p_from_q[0]).normalize_or_zero();
                if n_to != Vec3::ZERO {
                    let signed_from = (p0 - p_from_q[0]).dot(n_from);
                    let signed_to = diff.dot(n_to);
                    // Detect either crossing from outside -> inside OR resting closer than clearance.
                    if (signed_from >= -0.005 || signed_to >= -0.01) && signed_to < min_dist as f32 {
                        let d_f = f64::from(dist);
                        if closest_tri.is_none_or(|c| d_f < c.3) {
                            closest_tri = Some((t, cand - diff, n_to, d_f));
                        }
                    }
                }
                dist
            });
            if let Some((_t, q_on_tri, n_to, _d)) = closest_tri {
                let signed = (cand - q_on_tri).dot(n_to);
                let push = (min_dist as f32 - signed).clamp(0.0, cfg.max_body_push as f32);
                if push > 0.0 {
                    dx[i] += n_to * push;
                    stats.body_pushed += 1;
                }
            }
        }
    }

    // Phase 2: Cloth-cloth certified separating-plane DAT (VT + EE).
    let (cloth_clamped, min_frac) = truncate_cloth_cloth_dat(cloth, x, dx, cfg);
    stats.cloth_clamped = cloth_clamped;
    stats.min_cloth_step_frac = min_frac;
    stats
}

/// Truncates `dx` using certified VT and EE dividing planes so cloth cannot cross itself.
pub fn truncate_cloth_cloth_dat(
    cloth: &Cloth,
    x: &[Vec3],
    dx: &mut [Vec3],
    cfg: DatConfig,
) -> (usize, f64) {
    let n = cloth.at.len();
    if n == 0 {
        return (0, 1.0);
    }
    let gamma = cfg.gamma.clamp(0.05, 1.0);
    let pad = cfg.cloth_broadphase_margin as f32;
    let tris = &cloth.tris;
    let edges = cloth.edge_list();

    let tri_tree = Tree::new(tris.len(), |t| {
        let ids = tris[t as usize];
        let p = ids.map(|i| x[i as usize]);
        let d = ids.map(|i| dx[i as usize]);
        swept_bounds(&p, &d, 0.0)
    });
    let edge_tree = Tree::new(edges.len(), |e| {
        let ids = edges[e as usize];
        let p = ids.map(|i| x[i as usize]);
        let d = ids.map(|i| dx[i as usize]);
        swept_bounds(&p, &d, 0.0)
    });

    let mut t_lim = vec![1.0f64; n];

    // Vertex vs Triangle (VT).
    for v in 0..n {
        let pv = x[v];
        let dv = dx[v];
        let lo = pv.min(pv + dv) - pad;
        let hi = pv.max(pv + dv) + pad;
        let pv_d = pv.as_dvec3();
        let dv_d = dv.as_dvec3();
        tri_tree.touching(lo, hi, |t| {
            let ids = tris[t as usize];
            if ids.contains(&(v as u32)) {
                return;
            }
            let tri_d = ids.map(|i| x[i as usize].as_dvec3());
            let dtri_d = ids.map(|i| dx[i as usize].as_dvec3());
            let eps = pair_eps(pv_d, tri_d[0], tri_d[1], tri_d[2]);
            let Some(sep) = vt_separator(pv_d, tri_d, eps) else {
                return;
            };
            let pos_app = (-sep.normal.dot(dv_d)).max(0.0);
            let neg_app = sep
                .normal
                .dot(dtri_d[0])
                .max(sep.normal.dot(dtri_d[1]))
                .max(sep.normal.dot(dtri_d[2]))
                .max(0.0);
            let plane = division_plane(sep, pos_app, neg_app, eps);
            t_lim[v] = t_lim[v].min(plane_truncation_t(pv_d, dv_d, sep.normal, plane, gamma));
            let neg_n = -sep.normal;
            for k in 0..3 {
                let idx = ids[k] as usize;
                t_lim[idx] = t_lim[idx].min(plane_truncation_t(tri_d[k], dtri_d[k], neg_n, plane, gamma));
            }
        });
    }

    // Edge vs Edge (EE).
    for e in 0..edges.len() {
        let [a0, a1] = edges[e];
        let ea = [x[a0 as usize], x[a1 as usize]];
        let da = [dx[a0 as usize], dx[a1 as usize]];
        let (lo, hi) = swept_bounds(&ea, &da, pad);
        let ea_d = [ea[0].as_dvec3(), ea[1].as_dvec3()];
        let da_d = [da[0].as_dvec3(), da[1].as_dvec3()];
        edge_tree.touching(lo, hi, |f| {
            if (f as usize) <= e {
                return;
            }
            let [b0, b1] = edges[f as usize];
            if a0 == b0 || a0 == b1 || a1 == b0 || a1 == b1 {
                return;
            }
            let eb_d = [x[b0 as usize].as_dvec3(), x[b1 as usize].as_dvec3()];
            let db_d = [dx[b0 as usize].as_dvec3(), dx[b1 as usize].as_dvec3()];
            let eps = pair_eps(ea_d[0], ea_d[1], eb_d[0], eb_d[1]);
            let Some(sep) = ee_separator(ea_d, eb_d, eps) else {
                return;
            };
            let pos_app = (-sep.normal.dot(da_d[0])).max(-sep.normal.dot(da_d[1])).max(0.0);
            let neg_app = sep.normal.dot(db_d[0]).max(sep.normal.dot(db_d[1])).max(0.0);
            let plane = division_plane(sep, pos_app, neg_app, eps);
            for (idx, p, d) in [(a0 as usize, ea_d[0], da_d[0]), (a1 as usize, ea_d[1], da_d[1])] {
                t_lim[idx] = t_lim[idx].min(plane_truncation_t(p, d, sep.normal, plane, gamma));
            }
            let neg_n = -sep.normal;
            for (idx, p, d) in [(b0 as usize, eb_d[0], db_d[0]), (b1 as usize, eb_d[1], db_d[1])] {
                t_lim[idx] = t_lim[idx].min(plane_truncation_t(p, d, neg_n, plane, gamma));
            }
        });
    }

    let mut clamped = 0usize;
    let mut min_frac = 1.0f64;
    for i in 0..n {
        if t_lim[i] < 1.0 {
            dx[i] *= t_lim[i] as f32;
            clamped += 1;
            min_frac = min_frac.min(t_lim[i]);
        }
    }
    (clamped, min_frac)
}

/// Runs one closed-loop NeDO step using [`NedoNet`], `Whole` rigid-body transport,
/// asymmetric body-wins DAT, cloth-cloth DAT, and step-end plastic crease writeback.
pub fn nedo_step(
    cloth: &mut Cloth,
    body: &Body,
    dt: f32,
    rounds: usize,
    net: &NedoNet,
    history: &mut NedoHistory,
    cfg: DatConfig,
) -> NedoStepReport {
    let n = cloth.at.len();
    let x_start = cloth.at.clone();
    let y_pred = predicted_positions(cloth, dt);
    let frozen_normals = hinge_normals(cloth, &x_start);
    let graph = MeshGraph::from_cloth(cloth);
    let body_trees = BodyTrees::build(body);
    let pinned: Vec<bool> = cloth.light.iter().map(|&l| l <= 0.0).collect();

    let mut x_cur = x_start.clone();
    let mut report = NedoStepReport {
        rounds,
        min_cloth_step_frac: 1.0,
        ..NedoStepReport::default()
    };

    // Rigid body-frame warm start so DAT operates on residual deformation.
    if !body.from.is_empty() && body.from.len() == body.to.len() {
        let whole = Whole::new(body, 1);
        let mut dx_rigid: Vec<Vec3> = (0..n)
            .map(|i| if pinned[i] { Vec3::ZERO } else { whole.way(x_cur[i], 0.0) })
            .collect();
        let st = apply_body_wins_and_cloth_dat_with_trees(cloth, body, body_trees.as_ref(), &x_cur, &mut dx_rigid, cfg);
        for i in 0..n {
            x_cur[i] += dx_rigid[i];
        }
        report.body_clamped += st.body_clamped;
        report.body_pushed += st.body_pushed;
        report.cloth_clamped += st.cloth_clamped;
        report.min_cloth_step_frac = report.min_cloth_step_frac.min(st.min_cloth_step_frac);
    }

    let mut grad = vec![Vec3::ZERO; n];
    let mut dx = vec![Vec3::ZERO; n];
    let mut scratch = NedoScratch::new();
    report.initial_energy = energy_and_grad(cloth, &x_cur, &y_pred, dt, &frozen_normals, &mut grad).total();

    for _ in 0..rounds {
        energy_and_grad(cloth, &x_cur, &y_pred, dt, &frozen_normals, &mut grad);
        net.forward_into(&grad, history, &pinned, &graph, &mut scratch, &mut dx);
        for i in 0..n {
            if pinned[i] {
                dx[i] = Vec3::ZERO;
            }
        }
        let st = apply_body_wins_and_cloth_dat_with_trees(cloth, body, body_trees.as_ref(), &x_cur, &mut dx, cfg);
        for i in 0..n {
            x_cur[i] += dx[i];
        }
        report.body_clamped += st.body_clamped;
        report.body_pushed += st.body_pushed;
        report.cloth_clamped += st.cloth_clamped;
        report.min_cloth_step_frac = report.min_cloth_step_frac.min(st.min_cloth_step_frac);
    }

    report.final_energy = energy_and_grad(cloth, &x_cur, &y_pred, dt, &frozen_normals, &mut grad).total();
    update_hinge_creases(cloth, &x_cur, dt);
    cloth.at = x_cur;
    let inv_dt = 1.0 / dt.max(1.0e-8);
    for i in 0..n {
        cloth.speed[i] = if pinned[i] {
            Vec3::ZERO
        } else {
            (cloth.at[i] - x_start[i]) * inv_dt
        };
    }
    report
}

/// Runs one closed-loop step using backtracked steepest descent + body-wins/cloth-cloth DAT.
///
/// Serves as the energy-decreasing baseline alongside [`nedo_step`] before trained weights land.
pub fn nedo_step_descent(
    cloth: &mut Cloth,
    body: &Body,
    dt: f32,
    rounds: usize,
    cfg: DatConfig,
) -> NedoStepReport {
    let n = cloth.at.len();
    let x_start = cloth.at.clone();
    let y_pred = predicted_positions(cloth, dt);
    let frozen_normals = hinge_normals(cloth, &x_start);
    let body_trees = BodyTrees::build(body);
    let pinned: Vec<bool> = cloth.light.iter().map(|&l| l <= 0.0).collect();

    let mut x_cur = x_start.clone();
    let mut report = NedoStepReport {
        rounds,
        min_cloth_step_frac: 1.0,
        ..NedoStepReport::default()
    };

    if !body.from.is_empty() && body.from.len() == body.to.len() {
        let whole = Whole::new(body, 1);
        let mut dx_rigid: Vec<Vec3> = (0..n)
            .map(|i| if pinned[i] { Vec3::ZERO } else { whole.way(x_cur[i], 0.0) })
            .collect();
        let st = apply_body_wins_and_cloth_dat_with_trees(cloth, body, body_trees.as_ref(), &x_cur, &mut dx_rigid, cfg);
        for i in 0..n {
            x_cur[i] += dx_rigid[i];
        }
        report.body_clamped += st.body_clamped;
        report.body_pushed += st.body_pushed;
        report.cloth_clamped += st.cloth_clamped;
        report.min_cloth_step_frac = report.min_cloth_step_frac.min(st.min_cloth_step_frac);
    }

    let mut grad = vec![Vec3::ZERO; n];
    let mut cur_e = energy_and_grad(cloth, &x_cur, &y_pred, dt, &frozen_normals, &mut grad).total();
    report.initial_energy = cur_e;

    for _ in 0..rounds {
        let mut g_norm2 = 0.0f64;
        for g in &grad {
            g_norm2 += f64::from(g.length_squared());
        }
        if g_norm2 <= 1.0e-18 {
            break;
        }
        // Start from mass-scaled implicit step size, backtracking via Armijo line search.
        let mut step_scale = dt * dt;
        let mut accepted = false;
        let mut scratch = vec![Vec3::ZERO; n];
        let mut cand = vec![Vec3::ZERO; n];
        for _ in 0..16 {
            let mut dx: Vec<Vec3> = (0..n)
                .map(|i| {
                    if pinned[i] {
                        Vec3::ZERO
                    } else {
                        -grad[i] * (cloth.light[i] * step_scale)
                    }
                })
                .collect();
            let st = apply_body_wins_and_cloth_dat_with_trees(cloth, body, body_trees.as_ref(), &x_cur, &mut dx, cfg);
            for i in 0..n {
                cand[i] = x_cur[i] + dx[i];
            }
            let cand_e = energy_and_grad(cloth, &cand, &y_pred, dt, &frozen_normals, &mut scratch).total();
            if cand_e < cur_e {
                x_cur.copy_from_slice(&cand);
                grad.copy_from_slice(&scratch);
                cur_e = cand_e;
                report.body_clamped += st.body_clamped;
                report.body_pushed += st.body_pushed;
                report.cloth_clamped += st.cloth_clamped;
                report.min_cloth_step_frac = report.min_cloth_step_frac.min(st.min_cloth_step_frac);
                accepted = true;
                break;
            }
            step_scale *= 0.5;
        }
        if !accepted {
            break;
        }
    }

    report.final_energy = cur_e;
    update_hinge_creases(cloth, &x_cur, dt);
    cloth.at = x_cur;
    let inv_dt = 1.0 / dt.max(1.0e-8);
    for i in 0..n {
        cloth.speed[i] = if pinned[i] {
            Vec3::ZERO
        } else {
            (cloth.at[i] - x_start[i]) * inv_dt
        };
    }
    report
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

    /// Computes mean over each vertex's 1-ring neighbors in `f32` (zero vector if degree == 0).
    fn neighbor_mean_f32(&self, x: &[f32], width: usize, out: &mut [f32]) {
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
                    for (d, &s) in dst.iter_mut().zip(src) {
                        *d += s;
                    }
                }
                let inv = 1.0 / (end - start) as f32;
                for d in dst.iter_mut() {
                    *d *= inv;
                }
            }
        }
    }

    /// Computes mean over each vertex's 1-ring neighbors in `f64` (reference oracle).
    #[cfg(test)]
    fn neighbor_mean_f64(&self, x: &[f64], width: usize, out: &mut [f64]) {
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

/// Reusable scratch buffers for zero-allocation steady-state [`NedoNet::forward_into`] calls.
#[derive(Clone, Debug, Default)]
pub struct NedoScratch {
    raw_grad: Vec<Vec3>,
    peak: Vec<f64>,
    free_count: Vec<u64>,
    sq_sum: Vec<f64>,
    grad_rms: Vec<f64>,
    features: Vec<f32>,
    h: Vec<f32>,
    tmp_w: Vec<f32>,
    tmp_w2: Vec<f32>,
    tmp_mlp: Vec<f32>,
    dir_raw: Vec<f32>,
    pooled: Vec<f32>,
    scl_h: Vec<f32>,
    scl_raw: Vec<f32>,
    pub directions: Vec<Vec3>,
    pub alpha: Vec<f32>,
}

impl NedoScratch {
    #[must_use]
    pub fn new() -> Self {
        Self::default()
    }

    fn resize_for(&mut self, n: usize, n_comp: usize) {
        let w = NEDO_WIDTH;
        let mlp = 4 * w;
        self.raw_grad.resize(n, Vec3::ZERO);
        self.peak.resize(n_comp, 0.0);
        self.free_count.resize(n_comp, 0);
        self.sq_sum.resize(n_comp, 0.0);
        self.grad_rms.resize(n_comp, 0.0);
        self.features.resize(n * NEDO_IN_FEATURES, 0.0);
        self.h.resize(n * w, 0.0);
        self.tmp_w.resize(n * w, 0.0);
        self.tmp_w2.resize(n * w, 0.0);
        self.tmp_mlp.resize(n * mlp, 0.0);
        self.dir_raw.resize(n * 3, 0.0);
        self.pooled.resize(n_comp * w, 0.0);
        self.scl_h.resize(n_comp * w, 0.0);
        self.scl_raw.resize(n_comp * 3, 0.0);
        self.directions.resize(n, Vec3::ZERO);
        self.alpha.resize(n_comp, 0.0);
    }
}

/// Single-block NeDO graph optimizer (`LearnedOptimizer(width=96, depth=1)`).
///
/// `weights` keeps the exact flat row-major PyTorch `NEDO0001` buffer (`113_574` `f32`s);
/// `packed_f32` stores pre-transposed `[in_d, out_d]` linear weight slices (same `OFFSETS`
/// and `454 KB` L2-resident footprint) for cache-tiled `i-k-j` SIMD GEMMs.
#[derive(Clone, Debug)]
pub struct NedoNet {
    weights: Vec<f32>,
    packed_f32: Vec<f32>,
}

/// Pre-transposes every linear weight matrix `[out_d, in_d]` -> `[in_d, out_d]` in place
/// inside a matching `NEDO_PARAM_COUNT` buffer so biases/LayerNorms keep the same `OFFSETS`.
fn pack_weights_f32(weights: &[f32]) -> Vec<f32> {
    let mut packed = weights.to_vec();
    let w = NEDO_WIDTH;
    let mlp = 4 * w;
    for (w_off, out_d, in_d) in [
        (OFFSETS.enc0_w, w, NEDO_IN_FEATURES),
        (OFFSETS.enc1_w, w, w),
        (OFFSETS.b_proj_w, w, w),
        (OFFSETS.b_mlp0_w, mlp, w),
        (OFFSETS.b_mlp1_w, w, mlp),
        (OFFSETS.dir0_w, w, w),
        (OFFSETS.dir1_w, NEDO_OUT_FEATURES, w),
        (OFFSETS.scl0_w, w, w),
        (OFFSETS.scl1_w, NEDO_OUT_FEATURES, w),
    ] {
        let src = &weights[w_off..w_off + out_d * in_d];
        let dst = &mut packed[w_off..w_off + out_d * in_d];
        for o in 0..out_d {
            for c in 0..in_d {
                dst[c * out_d + o] = src[o * in_d + c];
            }
        }
    }
    packed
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
        let packed_f32 = pack_weights_f32(&weights);
        Ok(Self { weights, packed_f32 })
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

        let packed_f32 = pack_weights_f32(&weights);
        Self { weights, packed_f32 }
    }

    #[must_use]
    pub fn param_count(&self) -> usize {
        self.weights.len()
    }

    #[must_use]
    pub fn as_flat_weights(&self) -> &[f32] {
        &self.weights
    }

    /// Serializes weights to the certified little-endian `NEDO0001` binary format:
    /// - `[0..8]`   magic `b"NEDO0001"`
    /// - `[8..12]`  version (`u32` = `1`)
    /// - `[12..16]` `param_count` (`u32` = `113_574`)
    /// - `[16..20]` `input_dim` (`u32` = `9`)
    /// - `[20..24]` `hidden_dim` (`u32` = `96`)
    /// - `[24..28]` `output_dim` (`u32` = `3`)
    /// - `[28..32]` `depth` (`u32` = `1`)
    /// - `[32..]`   `param_count` little-endian IEEE-754 `f32` values in PyTorch row-major order.
    #[must_use]
    pub fn to_bytes(&self) -> Vec<u8> {
        let mut out = Vec::with_capacity(NEDO_WEIGHTS_BYTES);
        out.extend_from_slice(&NEDO_WEIGHTS_MAGIC);
        out.extend_from_slice(&NEDO_WEIGHTS_VERSION.to_le_bytes());
        out.extend_from_slice(&(NEDO_PARAM_COUNT as u32).to_le_bytes());
        out.extend_from_slice(&(NEDO_IN_FEATURES as u32).to_le_bytes());
        out.extend_from_slice(&(NEDO_WIDTH as u32).to_le_bytes());
        out.extend_from_slice(&(NEDO_OUT_FEATURES as u32).to_le_bytes());
        out.extend_from_slice(&(NEDO_DEPTH as u32).to_le_bytes());
        for &w in &self.weights {
            out.extend_from_slice(&w.to_le_bytes());
        }
        debug_assert_eq!(out.len(), NEDO_WEIGHTS_BYTES);
        out
    }

    /// Validates and decodes a `NEDO0001` weight buffer, rejecting wrong magic/version/dims,
    /// truncated or trailing bytes, and any `NaN`/`Inf` parameter.
    pub fn from_bytes(bytes: &[u8]) -> Result<Self, &'static str> {
        if bytes.len() < NEDO_HEADER_BYTES {
            return Err("NEDO0001 buffer truncated before end of 32-byte header");
        }
        if bytes[0..8] != NEDO_WEIGHTS_MAGIC {
            return Err("invalid NEDO0001 magic header");
        }
        let read_u32 = |off: usize| -> u32 {
            u32::from_le_bytes([bytes[off], bytes[off + 1], bytes[off + 2], bytes[off + 3]])
        };
        if read_u32(8) != NEDO_WEIGHTS_VERSION {
            return Err("unsupported NEDO0001 format version");
        }
        if read_u32(12) != NEDO_PARAM_COUNT as u32 {
            return Err("NEDO0001 param_count does not match 113,574");
        }
        if read_u32(16) != NEDO_IN_FEATURES as u32 {
            return Err("NEDO0001 input_dim does not match 9");
        }
        if read_u32(20) != NEDO_WIDTH as u32 {
            return Err("NEDO0001 hidden_dim does not match 96");
        }
        if read_u32(24) != NEDO_OUT_FEATURES as u32 {
            return Err("NEDO0001 output_dim does not match 3");
        }
        if read_u32(28) != NEDO_DEPTH as u32 {
            return Err("NEDO0001 depth does not match 1");
        }
        if bytes.len() != NEDO_WEIGHTS_BYTES {
            return Err("NEDO0001 payload length mismatch");
        }
        let mut weights = Vec::with_capacity(NEDO_PARAM_COUNT);
        for &chunk in bytes[NEDO_HEADER_BYTES..].as_chunks::<4>().0 {
            weights.push(f32::from_le_bytes(chunk));
        }
        Self::from_flat_weights(weights)
    }

    /// Writes weights to `path` in `NEDO0001` binary format.
    pub fn save_file(&self, path: impl AsRef<std::path::Path>) -> std::io::Result<()> {
        std::fs::write(path, self.to_bytes())
    }

    /// Reads and validates a `NEDO0001` weight file from `path`.
    pub fn load_file(path: impl AsRef<std::path::Path>) -> Result<Self, String> {
        let bytes = std::fs::read(path).map_err(|e| format!("failed to read weights: {e}"))?;
        Self::from_bytes(&bytes).map_err(str::to_owned)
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
        let mut next_history = history.clone();
        let mut scratch = NedoScratch::new();
        let mut moves = vec![Vec3::ZERO; gradient.len()];
        self.forward_into(gradient, &mut next_history, pinned, graph, &mut scratch, &mut moves);
        NedoStep {
            moves,
            directions: scratch.directions,
            alpha: scratch.alpha,
            history: next_history,
        }
    }

    /// Runs one deterministic forward pass reusing `scratch`, updating `history` in place
    /// and writing per-vertex displacements to `out_moves` (zero heap allocations once warmed).
    pub fn forward_into(
        &self,
        gradient: &[Vec3],
        history: &mut NedoHistory,
        pinned: &[bool],
        graph: &MeshGraph,
        scratch: &mut NedoScratch,
        out_moves: &mut [Vec3],
    ) {
        let n = gradient.len();
        let n_comp = graph.num_components();
        assert_eq!(pinned.len(), n, "pinned length must match vertex count");
        assert_eq!(history.last_gradient.len(), n, "last_gradient length mismatch");
        assert_eq!(history.last_update.len(), n, "last_update length mismatch");
        assert_eq!(history.log_scale.len(), n_comp, "log_scale length must match component count");
        assert_eq!(graph.component_ids.len(), n, "graph component_ids mismatch");
        assert_eq!(out_moves.len(), n, "out_moves length must match vertex count");

        scratch.resize_for(n, n_comp);

        // 1. Masked raw gradient & per-component RMS normalization (`node_features`).
        for i in 0..n {
            scratch.raw_grad[i] = if pinned[i] { Vec3::ZERO } else { gradient[i] };
        }
        component_free_rms_into(
            &scratch.raw_grad,
            pinned,
            &graph.component_ids,
            n_comp,
            &mut scratch.peak,
            &mut scratch.free_count,
            &mut scratch.sq_sum,
            &mut scratch.grad_rms,
        );
        for i in 0..n {
            let cid = graph.component_ids[i] as usize;
            let rms = scratch.grad_rms[cid];
            let ls = history.log_scale[cid];
            let us = [
                f64::from(ls.x).exp().max(F32_TINY),
                f64::from(ls.y).exp().max(F32_TINY),
                f64::from(ls.z).exp().max(F32_TINY),
            ];
            let lg = if pinned[i] { Vec3::ZERO } else { history.last_gradient[i] };
            let lu = if pinned[i] { Vec3::ZERO } else { history.last_update[i] };
            let base = i * NEDO_IN_FEATURES;
            let rg = scratch.raw_grad[i];
            scratch.features[base] = soft_clip(f64::from(rg.x) / rms) as f32;
            scratch.features[base + 1] = soft_clip(f64::from(rg.y) / rms) as f32;
            scratch.features[base + 2] = soft_clip(f64::from(rg.z) / rms) as f32;
            scratch.features[base + 3] = soft_clip(f64::from(lg.x) / rms) as f32;
            scratch.features[base + 4] = soft_clip(f64::from(lg.y) / rms) as f32;
            scratch.features[base + 5] = soft_clip(f64::from(lg.z) / rms) as f32;
            scratch.features[base + 6] = soft_clip(f64::from(lu.x) / us[0]) as f32;
            scratch.features[base + 7] = soft_clip(f64::from(lu.y) / us[1]) as f32;
            scratch.features[base + 8] = soft_clip(f64::from(lu.z) / us[2]) as f32;
        }

        // 2. Encode features -> MeanGraphBlock -> output LayerNorm (f32 packed tiled GEMM).
        let w = NEDO_WIDTH;
        let mlp = 4 * w;

        self.linear_rows(
            &scratch.features,
            n,
            (OFFSETS.enc0_w, OFFSETS.enc0_b, w, NEDO_IN_FEATURES),
            &mut scratch.tmp_w,
        );
        apply_silu_f32(&mut scratch.tmp_w);
        self.linear_rows(&scratch.tmp_w, n, (OFFSETS.enc1_w, OFFSETS.enc1_b, w, w), &mut scratch.h);

        // MeanGraphBlock: x += projection(neighbor_mean(norm1(x)))
        self.layer_norm_rows(
            &scratch.h,
            n,
            w,
            OFFSETS.b_ln1_w,
            OFFSETS.b_ln1_b,
            &mut scratch.tmp_w,
        );
        graph.neighbor_mean_f32(&scratch.tmp_w, w, &mut scratch.tmp_w2);
        self.linear_rows(
            &scratch.tmp_w2,
            n,
            (OFFSETS.b_proj_w, OFFSETS.b_proj_b, w, w),
            &mut scratch.tmp_w,
        );
        for (hv, &tv) in scratch.h.iter_mut().zip(&scratch.tmp_w) {
            *hv += tv;
        }

        // MeanGraphBlock: x += mlp(norm2(x))
        self.layer_norm_rows(
            &scratch.h,
            n,
            w,
            OFFSETS.b_ln2_w,
            OFFSETS.b_ln2_b,
            &mut scratch.tmp_w,
        );
        self.linear_rows(
            &scratch.tmp_w,
            n,
            (OFFSETS.b_mlp0_w, OFFSETS.b_mlp0_b, mlp, w),
            &mut scratch.tmp_mlp,
        );
        apply_gelu_f32(&mut scratch.tmp_mlp);
        self.linear_rows(
            &scratch.tmp_mlp,
            n,
            (OFFSETS.b_mlp1_w, OFFSETS.b_mlp1_b, w, mlp),
            &mut scratch.tmp_w,
        );
        for (hv, &tv) in scratch.h.iter_mut().zip(&scratch.tmp_w) {
            *hv += tv;
        }

        // Output norm.
        self.layer_norm_rows(
            &scratch.h,
            n,
            w,
            OFFSETS.out_ln_w,
            OFFSETS.out_ln_b,
            &mut scratch.tmp_w,
        );

        // 3. Direction head: tanh(Linear(SiLU(Linear(norm_h)))).
        self.linear_rows(
            &scratch.tmp_w,
            n,
            (OFFSETS.dir0_w, OFFSETS.dir0_b, w, w),
            &mut scratch.tmp_w2,
        );
        apply_silu_f32(&mut scratch.tmp_w2);
        self.linear_rows(
            &scratch.tmp_w2,
            n,
            (OFFSETS.dir1_w, OFFSETS.dir1_b, 3, w),
            &mut scratch.dir_raw,
        );
        for i in 0..n {
            scratch.directions[i] = Vec3::new(
                scratch.dir_raw[i * 3].tanh(),
                scratch.dir_raw[i * 3 + 1].tanh(),
                scratch.dir_raw[i * 3 + 2].tanh(),
            );
        }

        // 4. Scale head on per-component mean-pooled hidden features.
        scratch.pooled.fill(0.0);
        for i in 0..n {
            let cid = graph.component_ids[i] as usize;
            let src = &scratch.tmp_w[i * w..(i + 1) * w];
            let dst = &mut scratch.pooled[cid * w..(cid + 1) * w];
            for (d, &s) in dst.iter_mut().zip(src) {
                *d += s;
            }
        }
        for cid in 0..n_comp {
            let inv_len = 1.0 / graph.component_lengths[cid].max(1) as f32;
            let dst = &mut scratch.pooled[cid * w..(cid + 1) * w];
            for d in dst {
                *d *= inv_len;
            }
        }
        self.linear_rows(
            &scratch.pooled,
            n_comp,
            (OFFSETS.scl0_w, OFFSETS.scl0_b, w, w),
            &mut scratch.scl_h,
        );
        apply_silu_f32(&mut scratch.scl_h);
        self.linear_rows(
            &scratch.scl_h,
            n_comp,
            (OFFSETS.scl1_w, OFFSETS.scl1_b, 3, w),
            &mut scratch.scl_raw,
        );

        for cid in 0..n_comp {
            let prev = history.log_scale[cid];
            let ctrl = [
                2.0 * (scratch.scl_raw[cid * 3] / 2.0).tanh() - 1.0,
                2.0 * (scratch.scl_raw[cid * 3 + 1] / 2.0).tanh() - 1.0,
                2.0 * (scratch.scl_raw[cid * 3 + 2] / 2.0).tanh() - 1.0,
            ];
            let ls = Vec3::new(
                (prev.x + ctrl[0]).max(MIN_LOG_SCALE),
                (prev.y + ctrl[1]).max(MIN_LOG_SCALE),
                (prev.z + ctrl[2]).max(MIN_LOG_SCALE),
            );
            history.log_scale[cid] = ls;
            scratch.alpha[cid] = ((ls.x + ls.y + ls.z) / 3.0).exp();
        }

        // 5. Final per-vertex move = exp(log_scale[comp]) * direction.
        for i in 0..n {
            let ls = history.log_scale[graph.component_ids[i] as usize];
            let s = Vec3::new(ls.x.exp(), ls.y.exp(), ls.z.exp());
            out_moves[i] = s * scratch.directions[i];
        }
        history.last_gradient.copy_from_slice(&scratch.raw_grad);
        history.last_update.copy_from_slice(out_moves);
    }

    /// Dispatches to runtime-detected AVX2+FMA (`x86_64`), NEON (`aarch64`), or safe
    /// cache-tiled `f32` `i-k-j` fallback (`MR=4 x NR=16`).
    fn linear_rows(
        &self,
        input: &[f32],
        rows: usize,
        (w_off, b_off, out_d, in_d): (usize, usize, usize, usize),
        out: &mut [f32],
    ) {
        let wt = &self.packed_f32[w_off..w_off + in_d * out_d];
        let bs = &self.weights[b_off..b_off + out_d];

        if out_d >= 16 && out_d.is_multiple_of(16) {
            #[cfg(target_arch = "x86_64")]
            if std::arch::is_x86_feature_detected!("avx2")
                && std::arch::is_x86_feature_detected!("fma")
            {
                // SAFETY: guarded by runtime feature detection of both `avx2` and `fma`;
                // slice bounds are asserted inside `linear_rows_avx2_fma`.
                unsafe {
                    linear_rows_avx2_fma(input, rows, wt, bs, out_d, in_d, out);
                }
                return;
            }
            #[cfg(target_arch = "aarch64")]
            {
                linear_rows_safe_blocked(input, rows, wt, bs, out_d, in_d, out);
                return;
            }
            #[cfg(not(target_arch = "aarch64"))]
            {
                linear_rows_scalar_tiled(input, rows, wt, bs, out_d, in_d, out);
                return;
            }
        }

        // Tail path for narrow heads (`out_d == 3`).
        for r in 0..rows {
            let xr = &input[r * in_d..(r + 1) * in_d];
            let yr = &mut out[r * out_d..(r + 1) * out_d];
            yr.copy_from_slice(bs);
            for (c, &xv) in xr.iter().enumerate() {
                let wc = &wt[c * out_d..(c + 1) * out_d];
                for (y, &wv) in yr.iter_mut().zip(wc) {
                    *y += xv * wv;
                }
            }
        }
    }

    fn layer_norm_rows(
        &self,
        input: &[f32],
        rows: usize,
        width: usize,
        w_off: usize,
        b_off: usize,
        out: &mut [f32],
    ) {
        let gamma = &self.weights[w_off..w_off + width];
        let beta = &self.weights[b_off..b_off + width];
        let inv_w = 1.0 / width as f32;
        for r in 0..rows {
            let x = &input[r * width..(r + 1) * width];
            let y = &mut out[r * width..(r + 1) * width];
            let mean: f32 = x.iter().copied().sum::<f32>() * inv_w;
            let var: f32 = x.iter().map(|&v| (v - mean) * (v - mean)).sum::<f32>() * inv_w;
            let inv_std = 1.0 / (var + LN_EPS_F32).sqrt();
            for ((dst, &xv), (&gv, &bv)) in y.iter_mut().zip(x).zip(gamma.iter().zip(beta)) {
                *dst = (xv - mean) * inv_std * gv + bv;
            }
        }
    }
}

#[allow(clippy::too_many_arguments)]
fn component_free_rms_into(
    raw_grad: &[Vec3],
    pinned: &[bool],
    component_ids: &[u32],
    num_components: usize,
    peak: &mut [f64],
    free_count: &mut [u64],
    sq_sum: &mut [f64],
    out_rms: &mut [f64],
) {
    peak.fill(0.0);
    free_count.fill(0);
    sq_sum.fill(0.0);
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
    for (i, &g) in raw_grad.iter().enumerate() {
        let cid = component_ids[i] as usize;
        let p = if peak[cid] > 0.0 { peak[cid] } else { 1.0 };
        let sx = f64::from(g.x) / p;
        let sy = f64::from(g.y) / p;
        let sz = f64::from(g.z) / p;
        sq_sum[cid] += sx * sx + sy * sy + sz * sz;
    }
    for cid in 0..num_components {
        let count = (free_count[cid] * 3).max(1) as f64;
        let mean_sq = (sq_sum[cid] / count).max(F32_TINY);
        out_rms[cid] = (peak[cid] * mean_sq.sqrt()).max(F32_TINY);
    }
}

/// Exports a Savile [`Cloth`] (plus optional kinematic [`Body`] geometry/normals)
/// as a JSON training sample matching `tools/train_nedo.py --data <path>`.
#[must_use]
pub fn export_training_sample_json(
    name: &str,
    cloth: &Cloth,
    body: Option<&Body>,
    dt: f32,
) -> String {
    use std::fmt::Write;
    let mut s = String::with_capacity(64 * 1024);
    let push_f32 = |buf: &mut String, v: f32| {
        assert!(v.is_finite(), "non-finite f32 in training dataset export");
        write!(buf, "{v}").unwrap();
    };
    let push_vec3 = |buf: &mut String, v: Vec3| {
        buf.push('[');
        push_f32(buf, v.x);
        buf.push(',');
        push_f32(buf, v.y);
        buf.push(',');
        push_f32(buf, v.z);
        buf.push(']');
    };
    let push_vec2 = |buf: &mut String, v: bevy_math::Vec2| {
        buf.push('[');
        push_f32(buf, v.x);
        buf.push(',');
        push_f32(buf, v.y);
        buf.push(']');
    };
    let write_list = |buf: &mut String, n: usize, f: &mut dyn FnMut(&mut String, usize)| {
        buf.push('[');
        for i in 0..n {
            if i > 0 {
                buf.push(',');
            }
            f(buf, i);
        }
        buf.push(']');
    };

    let n0 = hinge_normals(cloth, &cloth.at);
    let weaves = cloth.weave_elements();
    let hinges = cloth.hinge_elements();
    let edges = cloth.edge_list();

    write!(s, "{{\"name\":\"{name}\",\"dt\":").unwrap();
    push_f32(&mut s, dt);
    s.push_str(",\"drag\":");
    push_f32(&mut s, cloth.drag);
    s.push_str(",\"gravity\":");
    push_vec3(&mut s, cloth.gravity);
    s.push_str(",\"x0\":");
    write_list(&mut s, cloth.at.len(), &mut |b, i| push_vec3(b, cloth.at[i]));
    s.push_str(",\"v0\":");
    write_list(&mut s, cloth.speed.len(), &mut |b, i| push_vec3(b, cloth.speed[i]));
    s.push_str(",\"inv_mass\":");
    write_list(&mut s, cloth.light.len(), &mut |b, i| push_f32(b, cloth.light[i]));
    s.push_str(",\"pinned\":");
    write_list(&mut s, cloth.light.len(), &mut |b, i| {
        b.push_str(if cloth.light[i] <= 0.0 { "true" } else { "false" });
    });
    s.push_str(",\"edges\":");
    write_list(&mut s, edges.len(), &mut |b, i| {
        write!(b, "[{},{}]", edges[i][0], edges[i][1]).unwrap();
    });
    s.push_str(",\"tris\":");
    write_list(&mut s, cloth.tris.len(), &mut |b, i| {
        write!(b, "[{},{},{}]", cloth.tris[i][0], cloth.tris[i][1], cloth.tris[i][2]).unwrap();
    });
    s.push_str(",\"weave_ids\":");
    write_list(&mut s, weaves.len(), &mut |b, i| {
        write!(b, "[{},{},{}]", weaves[i].ids[0], weaves[i].ids[1], weaves[i].ids[2]).unwrap();
    });
    s.push_str(",\"weave_u\":");
    write_list(&mut s, weaves.len(), &mut |b, i| push_vec2(b, weaves[i].u));
    s.push_str(",\"weave_v\":");
    write_list(&mut s, weaves.len(), &mut |b, i| push_vec2(b, weaves[i].v));
    s.push_str(",\"weave_soft\":");
    write_list(&mut s, weaves.len(), &mut |b, i| {
        b.push('[');
        for k in 0..3 {
            if k > 0 {
                b.push(',');
            }
            push_f32(b, weaves[i].soft[k]);
        }
        b.push(']');
    });
    s.push_str(",\"hinge_ids\":");
    write_list(&mut s, hinges.len(), &mut |b, i| {
        write!(
            b,
            "[{},{},{},{}]",
            hinges[i].ids[0], hinges[i].ids[1], hinges[i].ids[2], hinges[i].ids[3]
        )
        .unwrap();
    });
    s.push_str(",\"hinge_k\":");
    write_list(&mut s, hinges.len(), &mut |b, i| {
        b.push('[');
        for k in 0..4 {
            if k > 0 {
                b.push(',');
            }
            push_f32(b, hinges[i].k[k]);
        }
        b.push(']');
    });
    s.push_str(",\"hinge_soft\":");
    write_list(&mut s, hinges.len(), &mut |b, i| push_f32(b, hinges[i].soft));
    s.push_str(",\"hinge_set\":");
    write_list(&mut s, hinges.len(), &mut |b, i| push_f32(b, hinges[i].set));
    s.push_str(",\"hinge_n0\":");
    write_list(&mut s, n0.len(), &mut |b, i| push_vec3(b, n0[i]));

    if let Some(b) = body {
        let mut norms = vec![Vec3::ZERO; b.from.len()];
        for t in &b.tris {
            let [p0, p1, p2] = t.map(|i| b.from[i as usize]);
            let fnm = (p1 - p0).cross(p2 - p0);
            for &i in t {
                norms[i as usize] += fnm;
            }
        }
        for nm in &mut norms {
            *nm = nm.normalize_or(Vec3::Y);
        }
        s.push_str(",\"body_verts\":");
        write_list(&mut s, b.from.len(), &mut |buf, i| push_vec3(buf, b.from[i]));
        s.push_str(",\"body_tris\":");
        write_list(&mut s, b.tris.len(), &mut |buf, i| {
            write!(buf, "[{},{},{}]", b.tris[i][0], b.tris[i][1], b.tris[i][2]).unwrap();
        });
        s.push_str(",\"body_normals\":");
        write_list(&mut s, norms.len(), &mut |buf, i| push_vec3(buf, norms[i]));
    }
    s.push('}');
    s
}

#[inline]
fn soft_clip(v: f64) -> f64 {
    10.0 * (v / 10.0).tanh()
}

/// Safe `MR=4 x NR=16` `i-k-j` fallback GEMM over pre-transposed `f32` weights (`[in_d, out_d]`).
fn linear_rows_scalar_tiled(
    input: &[f32],
    rows: usize,
    wt: &[f32],
    bs: &[f32],
    out_d: usize,
    in_d: usize,
    out: &mut [f32],
) {
    let tiles = rows / 4;
    for t in 0..tiles {
        let r0 = t * 4;
        let x0 = &input[r0 * in_d..(r0 + 1) * in_d];
        let x1 = &input[(r0 + 1) * in_d..(r0 + 2) * in_d];
        let x2 = &input[(r0 + 2) * in_d..(r0 + 3) * in_d];
        let x3 = &input[(r0 + 3) * in_d..(r0 + 4) * in_d];

        let mut o0 = 0usize;
        while o0 < out_d {
            let b_arr: [f32; 16] = bs[o0..o0 + 16].try_into().unwrap();
            let mut acc = [b_arr; 4];
            for c in 0..in_d {
                let w_c: &[f32; 16] = wt[c * out_d + o0..c * out_d + o0 + 16]
                    .try_into()
                    .unwrap();
                let (v0, v1, v2, v3) = (x0[c], x1[c], x2[c], x3[c]);
                for j in 0..16 {
                    let wv = w_c[j];
                    acc[0][j] += v0 * wv;
                    acc[1][j] += v1 * wv;
                    acc[2][j] += v2 * wv;
                    acc[3][j] += v3 * wv;
                }
            }
            for rr in 0..4 {
                out[(r0 + rr) * out_d + o0..(r0 + rr) * out_d + o0 + 16]
                    .copy_from_slice(&acc[rr]);
            }
            o0 += 16;
        }
    }
    for r in (tiles * 4)..rows {
        let xr = &input[r * in_d..(r + 1) * in_d];
        let yr = &mut out[r * out_d..(r + 1) * out_d];
        yr.copy_from_slice(bs);
        for (c, &xv) in xr.iter().enumerate() {
            let wc = &wt[c * out_d..(c + 1) * out_d];
            for (y, &wv) in yr.iter_mut().zip(wc) {
                *y += xv * wv;
            }
        }
    }
}

/// Runtime-dispatched AVX2+FMA `MR=4 x NR=16` micro-kernel (`8` YMM accumulators +
/// `2` weight vectors + `4` broadcast scalars = `14/16` YMM registers, zero spills).
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2,fma")]
unsafe fn linear_rows_avx2_fma(
    input: &[f32],
    rows: usize,
    wt: &[f32],
    bs: &[f32],
    out_d: usize,
    in_d: usize,
    out: &mut [f32],
) {
    use std::arch::x86_64::{_mm256_fmadd_ps, _mm256_loadu_ps, _mm256_set1_ps, _mm256_storeu_ps};
    assert!(out_d >= 16 && out_d.is_multiple_of(16));
    assert!(input.len() >= rows * in_d);
    assert!(wt.len() >= in_d * out_d);
    assert!(bs.len() >= out_d);
    assert!(out.len() >= rows * out_d);

    let tiles = rows / 4;
    let in_ptr = input.as_ptr();
    let wt_ptr = wt.as_ptr();
    let bs_ptr = bs.as_ptr();
    let out_ptr = out.as_mut_ptr();

    for t in 0..tiles {
        let r0 = t * 4;
        let x0_base = r0 * in_d;
        let x1_base = (r0 + 1) * in_d;
        let x2_base = (r0 + 2) * in_d;
        let x3_base = (r0 + 3) * in_d;

        let mut o0 = 0usize;
        while o0 < out_d {
            // SAFETY: asserts above guarantee `o0 + 16 <= out_d <= bs.len()`,
            // `c * out_d + o0 + 16 <= in_d * out_d <= wt.len()`,
            // `(r0 + 3) * in_d + c < rows * in_d <= input.len()`, and
            // `(r0 + 3) * out_d + o0 + 16 <= rows * out_d <= out.len()`.
            unsafe {
                let b0 = _mm256_loadu_ps(bs_ptr.add(o0));
                let b1 = _mm256_loadu_ps(bs_ptr.add(o0 + 8));
                let (mut a00, mut a01) = (b0, b1);
                let (mut a10, mut a11) = (b0, b1);
                let (mut a20, mut a21) = (b0, b1);
                let (mut a30, mut a31) = (b0, b1);

                for c in 0..in_d {
                    let wp = wt_ptr.add(c * out_d + o0);
                    let w0 = _mm256_loadu_ps(wp);
                    let w1 = _mm256_loadu_ps(wp.add(8));

                    let v0 = _mm256_set1_ps(*in_ptr.add(x0_base + c));
                    let v1 = _mm256_set1_ps(*in_ptr.add(x1_base + c));
                    let v2 = _mm256_set1_ps(*in_ptr.add(x2_base + c));
                    let v3 = _mm256_set1_ps(*in_ptr.add(x3_base + c));

                    a00 = _mm256_fmadd_ps(v0, w0, a00);
                    a01 = _mm256_fmadd_ps(v0, w1, a01);
                    a10 = _mm256_fmadd_ps(v1, w0, a10);
                    a11 = _mm256_fmadd_ps(v1, w1, a11);
                    a20 = _mm256_fmadd_ps(v2, w0, a20);
                    a21 = _mm256_fmadd_ps(v2, w1, a21);
                    a30 = _mm256_fmadd_ps(v3, w0, a30);
                    a31 = _mm256_fmadd_ps(v3, w1, a31);
                }

                let y0 = out_ptr.add(r0 * out_d + o0);
                _mm256_storeu_ps(y0, a00);
                _mm256_storeu_ps(y0.add(8), a01);
                let y1 = out_ptr.add((r0 + 1) * out_d + o0);
                _mm256_storeu_ps(y1, a10);
                _mm256_storeu_ps(y1.add(8), a11);
                let y2 = out_ptr.add((r0 + 2) * out_d + o0);
                _mm256_storeu_ps(y2, a20);
                _mm256_storeu_ps(y2.add(8), a21);
                let y3 = out_ptr.add((r0 + 3) * out_d + o0);
                _mm256_storeu_ps(y3, a30);
                _mm256_storeu_ps(y3.add(8), a31);
            }
            o0 += 16;
        }
    }

    for r in (tiles * 4)..rows {
        let xr_base = r * in_d;
        let mut o0 = 0usize;
        while o0 < out_d {
            // SAFETY: same bounds as above for `r < rows`, `o0 + 16 <= out_d`, `c < in_d`.
            unsafe {
                let mut a0 = _mm256_loadu_ps(bs_ptr.add(o0));
                let mut a1 = _mm256_loadu_ps(bs_ptr.add(o0 + 8));
                for c in 0..in_d {
                    let wp = wt_ptr.add(c * out_d + o0);
                    let w0 = _mm256_loadu_ps(wp);
                    let w1 = _mm256_loadu_ps(wp.add(8));
                    let xv = _mm256_set1_ps(*in_ptr.add(xr_base + c));
                    a0 = _mm256_fmadd_ps(xv, w0, a0);
                    a1 = _mm256_fmadd_ps(xv, w1, a1);
                }
                let yr = out_ptr.add(r * out_d + o0);
                _mm256_storeu_ps(yr, a0);
                _mm256_storeu_ps(yr.add(8), a1);
            }
            o0 += 16;
        }
    }
}

/// Safe, zero-`unsafe` cache-blocked GEMM (`NR=16`, `MR=4`, `KC=128` packed `8 KiB` weight
/// panel) for `out_d` multiples of 16. Keeps `wt[k..k+128, o0..o0+16]` contiguous in L1D and
/// uses 16 accumulators (+ 4 weight + 4 scalar broadcasts = 24/32 NEON registers, zero spills).
/// For large matrices (`rows * in_d * out_d >= 512_000`), shards row tiles across up to 4
/// worker threads with zero false sharing on `out`.
#[cfg(target_arch = "aarch64")]
fn linear_rows_safe_blocked(
    input: &[f32],
    rows: usize,
    wt: &[f32],
    bs: &[f32],
    out_d: usize,
    in_d: usize,
    out: &mut [f32],
) {
    assert!(out_d >= 16 && out_d.is_multiple_of(16));
    assert!(input.len() >= rows * in_d);
    assert!(wt.len() >= in_d * out_d);
    assert!(bs.len() >= out_d);
    assert!(out.len() >= rows * out_d);

    let tile_rows = 4usize;
    let total_macs = rows * in_d * out_d;
    let threads = if total_macs >= 512_000 && rows >= 32 {
        std::thread::available_parallelism().map(|c| c.get()).unwrap_or(4).min(4)
    } else {
        1
    };

    let run_chunk = |in_chunk: &[f32], out_chunk: &mut [f32]| {
        let c_rows = out_chunk.len() / out_d;
        const KC: usize = 128;
        let mut w_pack = [[0.0f32; 16]; KC];
        let mut o0 = 0usize;
        while o0 < out_d {
            let b_arr: [f32; 16] = bs[o0..o0 + 16].try_into().unwrap();
            let mut k0 = 0usize;
            while k0 < in_d {
                let k_len = (in_d - k0).min(KC);
                for kk in 0..k_len {
                    let src = (k0 + kk) * out_d + o0;
                    w_pack[kk].copy_from_slice(&wt[src..src + 16]);
                }
                let wp = &w_pack[..k_len];
                let first_k = k0 == 0;
                let mut r0 = 0usize;
                while r0 + tile_rows <= c_rows {
                    let x0 = &in_chunk[r0 * in_d + k0..][..k_len];
                    let x1 = &in_chunk[(r0 + 1) * in_d + k0..][..k_len];
                    let x2 = &in_chunk[(r0 + 2) * in_d + k0..][..k_len];
                    let x3 = &in_chunk[(r0 + 3) * in_d + k0..][..k_len];
                    let (mut a0, mut a1, mut a2, mut a3) = if first_k {
                        (b_arr, b_arr, b_arr, b_arr)
                    } else {
                        (
                            out_chunk[r0 * out_d + o0..][..16].try_into().unwrap(),
                            out_chunk[(r0 + 1) * out_d + o0..][..16].try_into().unwrap(),
                            out_chunk[(r0 + 2) * out_d + o0..][..16].try_into().unwrap(),
                            out_chunk[(r0 + 3) * out_d + o0..][..16].try_into().unwrap(),
                        )
                    };
                    for kk in 0..k_len {
                        let wv = wp[kk];
                        let (v0, v1, v2, v3) = (x0[kk], x1[kk], x2[kk], x3[kk]);
                        for j in 0..16 {
                            let wj = wv[j];
                            a0[j] = v0.mul_add(wj, a0[j]);
                            a1[j] = v1.mul_add(wj, a1[j]);
                            a2[j] = v2.mul_add(wj, a2[j]);
                            a3[j] = v3.mul_add(wj, a3[j]);
                        }
                    }
                    out_chunk[r0 * out_d + o0..][..16].copy_from_slice(&a0);
                    out_chunk[(r0 + 1) * out_d + o0..][..16].copy_from_slice(&a1);
                    out_chunk[(r0 + 2) * out_d + o0..][..16].copy_from_slice(&a2);
                    out_chunk[(r0 + 3) * out_d + o0..][..16].copy_from_slice(&a3);
                    r0 += tile_rows;
                }
                for r in r0..c_rows {
                    let xr = &in_chunk[r * in_d + k0..][..k_len];
                    let mut acc: [f32; 16] = if first_k {
                        b_arr
                    } else {
                        out_chunk[r * out_d + o0..][..16].try_into().unwrap()
                    };
                    for kk in 0..k_len {
                        let wv = wp[kk];
                        let xv = xr[kk];
                        for j in 0..16 {
                            acc[j] = xv.mul_add(wv[j], acc[j]);
                        }
                    }
                    out_chunk[r * out_d + o0..][..16].copy_from_slice(&acc);
                }
                k0 += KC;
            }
            o0 += 16;
        }
    };

    if threads <= 1 {
        run_chunk(&input[..rows * in_d], &mut out[..rows * out_d]);
    } else {
        let row_tiles = rows.div_ceil(tile_rows);
        let per_rows = row_tiles.div_ceil(threads) * tile_rows;
        std::thread::scope(|s| {
            let mut in_rem = &input[..rows * in_d];
            let mut out_rem = &mut out[..rows * out_d];
            while !out_rem.is_empty() {
                let take_rows = (out_rem.len() / out_d).min(per_rows);
                let (in_c, in_rest) = in_rem.split_at(take_rows * in_d);
                let (out_c, out_rest) = out_rem.split_at_mut(take_rows * out_d);
                in_rem = in_rest;
                out_rem = out_rest;
                s.spawn(move || run_chunk(in_c, out_c));
            }
        });
    }
}

/// Baseline NEON `MR=4 x NR=8` FMA micro-kernel for `aarch64` (Apple Silicon / ARM64).
#[cfg(all(target_arch = "aarch64", test))]
fn linear_rows_neon(
    input: &[f32],
    rows: usize,
    wt: &[f32],
    bs: &[f32],
    out_d: usize,
    in_d: usize,
    out: &mut [f32],
) {
    use std::arch::aarch64::{vdupq_n_f32, vfmaq_f32, vld1q_f32, vst1q_f32};
    assert!(out_d >= 8 && out_d.is_multiple_of(8));
    assert!(input.len() >= rows * in_d);
    assert!(wt.len() >= in_d * out_d);
    assert!(bs.len() >= out_d);
    assert!(out.len() >= rows * out_d);

    let tiles = rows / 4;
    let in_ptr = input.as_ptr();
    let wt_ptr = wt.as_ptr();
    let bs_ptr = bs.as_ptr();
    let out_ptr = out.as_mut_ptr();

    for t in 0..tiles {
        let r0 = t * 4;
        let x0_base = r0 * in_d;
        let x1_base = (r0 + 1) * in_d;
        let x2_base = (r0 + 2) * in_d;
        let x3_base = (r0 + 3) * in_d;
        let mut o0 = 0usize;
        while o0 < out_d {
            // SAFETY: asserts above guarantee all 8-wide loads/stores stay within slices.
            unsafe {
                let b0 = vld1q_f32(bs_ptr.add(o0));
                let b1 = vld1q_f32(bs_ptr.add(o0 + 4));
                let (mut a00, mut a01) = (b0, b1);
                let (mut a10, mut a11) = (b0, b1);
                let (mut a20, mut a21) = (b0, b1);
                let (mut a30, mut a31) = (b0, b1);
                for c in 0..in_d {
                    let wp = wt_ptr.add(c * out_d + o0);
                    let w0 = vld1q_f32(wp);
                    let w1 = vld1q_f32(wp.add(4));
                    let v0 = vdupq_n_f32(*in_ptr.add(x0_base + c));
                    let v1 = vdupq_n_f32(*in_ptr.add(x1_base + c));
                    let v2 = vdupq_n_f32(*in_ptr.add(x2_base + c));
                    let v3 = vdupq_n_f32(*in_ptr.add(x3_base + c));
                    a00 = vfmaq_f32(a00, v0, w0);
                    a01 = vfmaq_f32(a01, v0, w1);
                    a10 = vfmaq_f32(a10, v1, w0);
                    a11 = vfmaq_f32(a11, v1, w1);
                    a20 = vfmaq_f32(a20, v2, w0);
                    a21 = vfmaq_f32(a21, v2, w1);
                    a30 = vfmaq_f32(a30, v3, w0);
                    a31 = vfmaq_f32(a31, v3, w1);
                }
                let y0 = out_ptr.add(r0 * out_d + o0);
                vst1q_f32(y0, a00);
                vst1q_f32(y0.add(4), a01);
                let y1 = out_ptr.add((r0 + 1) * out_d + o0);
                vst1q_f32(y1, a10);
                vst1q_f32(y1.add(4), a11);
                let y2 = out_ptr.add((r0 + 2) * out_d + o0);
                vst1q_f32(y2, a20);
                vst1q_f32(y2.add(4), a21);
                let y3 = out_ptr.add((r0 + 3) * out_d + o0);
                vst1q_f32(y3, a30);
                vst1q_f32(y3.add(4), a31);
            }
            o0 += 8;
        }
    }
    for r in (tiles * 4)..rows {
        let xr_base = r * in_d;
        let mut o0 = 0usize;
        while o0 < out_d {
            // SAFETY: asserts above guarantee all 8-wide loads/stores stay within slices.
            unsafe {
                let mut a0 = vld1q_f32(bs_ptr.add(o0));
                let mut a1 = vld1q_f32(bs_ptr.add(o0 + 4));
                for c in 0..in_d {
                    let wp = wt_ptr.add(c * out_d + o0);
                    let w0 = vld1q_f32(wp);
                    let w1 = vld1q_f32(wp.add(4));
                    let xv = vdupq_n_f32(*in_ptr.add(xr_base + c));
                    a0 = vfmaq_f32(a0, xv, w0);
                    a1 = vfmaq_f32(a1, xv, w1);
                }
                let yr = out_ptr.add(r * out_d + o0);
                vst1q_f32(yr, a0);
                vst1q_f32(yr.add(4), a1);
            }
            o0 += 8;
        }
    }
}

/// Safe branchless degree-6 range-reduced `exp(x)` in `f32` (max rel err `2.14e-7` on `[-10, 10]`).
/// Auto-vectorizes cleanly without `libm` calls.
#[inline]
fn fast_exp_f32(x: f32) -> f32 {
    const LOG2E: f32 = std::f32::consts::LOG2_E;
    const LN2_HI: f32 = 0.693_145_75;
    const LN2_LO: f32 = 1.428_606_8e-6;
    let xc = x.clamp(-87.0, 87.0);
    let k = (xc * LOG2E + 0.5).floor().clamp(-126.0, 126.0);
    let r = (xc - k * LN2_HI) - k * LN2_LO;
    let p = ((((((1.0 / 720.0) * r + 1.0 / 120.0) * r + 1.0 / 24.0) * r + 1.0 / 6.0) * r + 0.5)
        * r
        + 1.0)
        * r
        + 1.0;
    let pow2k = f32::from_bits(((k as i32 + 127) as u32) << 23);
    p * pow2k
}

#[inline]
fn silu_f32(x: f32) -> f32 {
    x / (1.0 + fast_exp_f32(-x))
}

/// Exact `erf` approximation in `f32` (Abramowitz & Stegun 7.1.26, max abs error `< 1.5e-7`)
/// using branchless [`fast_exp_f32`].
#[inline]
fn erf_approx_f32(x: f32) -> f32 {
    let sign = if x < 0.0 { -1.0 } else { 1.0 };
    let ax = x.abs();
    let t = 1.0 / (1.0 + 0.3275911 * ax);
    let poly = (((((1.0614054 * t - 1.453152) * t) + 1.4214137) * t - 0.28449674) * t
        + 0.2548296)
        * t;
    sign * (1.0 - poly * fast_exp_f32(-ax * ax))
}

#[inline]
fn gelu_exact_f32(x: f32) -> f32 {
    0.5 * x * (1.0 + erf_approx_f32(x * std::f32::consts::FRAC_1_SQRT_2))
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2,fma")]
unsafe fn fast_exp_avx2_fma(x: std::arch::x86_64::__m256) -> std::arch::x86_64::__m256 {
    use std::arch::x86_64::{
        _mm256_add_epi32, _mm256_castsi256_ps, _mm256_cvttps_epi32, _mm256_floor_ps,
        _mm256_fmadd_ps, _mm256_fnmadd_ps, _mm256_max_ps, _mm256_min_ps, _mm256_mul_ps,
        _mm256_set1_epi32, _mm256_set1_ps, _mm256_slli_epi32,
    };
    let xc = _mm256_min_ps(_mm256_max_ps(x, _mm256_set1_ps(-87.0)), _mm256_set1_ps(87.0));
    let k = _mm256_min_ps(
        _mm256_max_ps(
            _mm256_floor_ps(_mm256_fmadd_ps(
                xc,
                _mm256_set1_ps(std::f32::consts::LOG2_E),
                _mm256_set1_ps(0.5),
            )),
            _mm256_set1_ps(-126.0),
        ),
        _mm256_set1_ps(126.0),
    );
    let r = _mm256_fnmadd_ps(
        k,
        _mm256_set1_ps(1.428_606_8e-6),
        _mm256_fnmadd_ps(k, _mm256_set1_ps(0.693_145_75), xc),
    );
    let mut p = _mm256_fmadd_ps(_mm256_set1_ps(1.0 / 720.0), r, _mm256_set1_ps(1.0 / 120.0));
    p = _mm256_fmadd_ps(p, r, _mm256_set1_ps(1.0 / 24.0));
    p = _mm256_fmadd_ps(p, r, _mm256_set1_ps(1.0 / 6.0));
    p = _mm256_fmadd_ps(p, r, _mm256_set1_ps(0.5));
    p = _mm256_fmadd_ps(p, r, _mm256_set1_ps(1.0));
    p = _mm256_fmadd_ps(p, r, _mm256_set1_ps(1.0));
    let pow2k = _mm256_castsi256_ps(_mm256_slli_epi32(
        _mm256_add_epi32(_mm256_cvttps_epi32(k), _mm256_set1_epi32(127)),
        23,
    ));
    _mm256_mul_ps(p, pow2k)
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2,fma")]
unsafe fn apply_silu_avx2_fma(data: &mut [f32]) {
    use std::arch::x86_64::{
        _mm256_add_ps, _mm256_div_ps, _mm256_loadu_ps, _mm256_set1_ps, _mm256_storeu_ps,
        _mm256_sub_ps,
    };
    let len = data.len();
    let ptr = data.as_mut_ptr();
    let one = _mm256_set1_ps(1.0);
    let zero = _mm256_set1_ps(0.0);
    let mut i = 0usize;
    while i + 8 <= len {
        // SAFETY: `i + 8 <= len` guarantees valid 8-float load/store inside `data`.
        unsafe {
            let x = _mm256_loadu_ps(ptr.add(i));
            let ex = fast_exp_avx2_fma(_mm256_sub_ps(zero, x));
            let y = _mm256_div_ps(x, _mm256_add_ps(one, ex));
            _mm256_storeu_ps(ptr.add(i), y);
        }
        i += 8;
    }
    for v in &mut data[i..] {
        *v = silu_f32(*v);
    }
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2,fma")]
unsafe fn apply_gelu_avx2_fma(data: &mut [f32]) {
    use std::arch::x86_64::{
        _mm256_add_ps, _mm256_and_ps, _mm256_div_ps, _mm256_fmadd_ps, _mm256_loadu_ps,
        _mm256_mul_ps, _mm256_set1_ps, _mm256_storeu_ps, _mm256_sub_ps, _mm256_xor_ps,
    };
    let len = data.len();
    let ptr = data.as_mut_ptr();
    let inv_sqrt2 = _mm256_set1_ps(std::f32::consts::FRAC_1_SQRT_2);
    let half = _mm256_set1_ps(0.5);
    let one = _mm256_set1_ps(1.0);
    let zero = _mm256_set1_ps(0.0);
    let abs_mask = _mm256_set1_ps(f32::from_bits(0x7FFF_FFFF));
    let sign_mask = _mm256_set1_ps(f32::from_bits(0x8000_0000));
    let p_a = _mm256_set1_ps(0.327_591_1);
    let c5 = _mm256_set1_ps(1.061_405_4);
    let c4 = _mm256_set1_ps(-1.453_152);
    let c3 = _mm256_set1_ps(1.421_413_7);
    let c2 = _mm256_set1_ps(-0.284_496_74);
    let c1 = _mm256_set1_ps(0.254_829_6);
    let mut i = 0usize;
    while i + 8 <= len {
        // SAFETY: `i + 8 <= len` guarantees valid 8-float load/store inside `data`.
        unsafe {
            let x = _mm256_loadu_ps(ptr.add(i));
            let xs = _mm256_mul_ps(x, inv_sqrt2);
            let ax = _mm256_and_ps(xs, abs_mask);
            let sgn = _mm256_and_ps(xs, sign_mask);
            let t = _mm256_div_ps(one, _mm256_fmadd_ps(p_a, ax, one));
            let mut poly = _mm256_fmadd_ps(c5, t, c4);
            poly = _mm256_fmadd_ps(poly, t, c3);
            poly = _mm256_fmadd_ps(poly, t, c2);
            poly = _mm256_fmadd_ps(poly, t, c1);
            poly = _mm256_mul_ps(poly, t);
            let neg_ax2 = _mm256_sub_ps(zero, _mm256_mul_ps(ax, ax));
            let e = _mm256_sub_ps(one, _mm256_mul_ps(poly, fast_exp_avx2_fma(neg_ax2)));
            let erf = _mm256_xor_ps(e, sgn);
            let y = _mm256_mul_ps(_mm256_mul_ps(half, x), _mm256_add_ps(one, erf));
            _mm256_storeu_ps(ptr.add(i), y);
        }
        i += 8;
    }
    for v in &mut data[i..] {
        *v = gelu_exact_f32(*v);
    }
}

fn apply_silu_f32(data: &mut [f32]) {
    #[cfg(target_arch = "x86_64")]
    if std::arch::is_x86_feature_detected!("avx2") && std::arch::is_x86_feature_detected!("fma") {
        // SAFETY: guarded by runtime feature detection of both `avx2` and `fma`.
        unsafe {
            apply_silu_avx2_fma(data);
        }
        return;
    }
    for v in data {
        *v = silu_f32(*v);
    }
}

fn apply_gelu_f32(data: &mut [f32]) {
    #[cfg(target_arch = "x86_64")]
    if std::arch::is_x86_feature_detected!("avx2") && std::arch::is_x86_feature_detected!("fma") {
        // SAFETY: guarded by runtime feature detection of both `avx2` and `fma`.
        unsafe {
            apply_gelu_avx2_fma(data);
        }
        return;
    }
    for v in data {
        *v = gelu_exact_f32(*v);
    }
}

#[cfg(test)]
#[inline]
fn silu_f64(x: f64) -> f64 {
    x / (1.0 + (-x).exp())
}

#[cfg(test)]
#[inline]
fn erf_approx_f64(x: f64) -> f64 {
    let sign = if x < 0.0 { -1.0 } else { 1.0 };
    let ax = x.abs();
    let t = 1.0 / (1.0 + 0.3275911 * ax);
    let poly = (((((1.061405429 * t - 1.453152027) * t) + 1.421413741) * t - 0.284496736) * t
        + 0.254829592)
        * t;
    sign * (1.0 - poly * (-ax * ax).exp())
}

#[cfg(test)]
#[inline]
fn gelu_exact_f64(x: f64) -> f64 {
    0.5 * x * (1.0 + erf_approx_f64(x * std::f64::consts::FRAC_1_SQRT_2))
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

    fn uv_sphere(center: Vec3, radius: f32, rings: usize, segs: usize) -> (Vec<Vec3>, Vec<[u32; 3]>) {
        let mut verts = Vec::with_capacity(2 + (rings - 1) * segs);
        verts.push(center + Vec3::new(0.0, radius, 0.0)); // top pole = 0
        for r in 1..rings {
            let theta = std::f32::consts::PI * r as f32 / rings as f32;
            let (st, ct) = theta.sin_cos();
            for s in 0..segs {
                let phi = std::f32::consts::TAU * s as f32 / segs as f32;
                let (sp, cp) = phi.sin_cos();
                verts.push(center + Vec3::new(radius * st * cp, radius * ct, radius * st * sp));
            }
        }
        let bot = verts.len() as u32;
        verts.push(center - Vec3::new(0.0, radius, 0.0));

        let mut tris = Vec::new();
        for s in 0..segs {
            let sn = (s + 1) % segs;
            tris.push([0, 1 + sn as u32, 1 + s as u32]);
        }
        for r in 0..rings - 2 {
            let row0 = 1 + (r * segs) as u32;
            let row1 = row0 + segs as u32;
            for s in 0..segs {
                let sn = (s + 1) % segs;
                tris.push([row0 + s as u32, row0 + sn as u32, row1 + sn as u32]);
                tris.push([row0 + s as u32, row1 + sn as u32, row1 + s as u32]);
            }
        }
        let last_row = 1 + ((rings - 2) * segs) as u32;
        for s in 0..segs {
            let sn = (s + 1) % segs;
            tris.push([bot, last_row + s as u32, last_row + sn as u32]);
        }
        (verts, tris)
    }

    fn flat_horizontal_sheet(w: f32, h: f32, edge: f32, y: f32) -> crate::Sewn {
        let mut s = sheet(w, h, edge);
        for p in &mut s.at {
            *p = Vec3::new(p.x - 0.5 * w, y, p.y - 0.5 * h);
        }
        s
    }

    #[test]
    fn body_wins_dat_truncates_cloth_and_preserves_moving_body() {
        let g = flat_horizontal_sheet(0.24, 0.24, 0.06, 0.10);
        let mut cloth = Cloth::new();
        cloth.wear(&g, &Fabric::JERSEY);
        let radius = 0.06f32;
        let (from, tris) = uv_sphere(Vec3::new(0.0, 0.02, 0.0), radius, 12, 20);
        let to_center = Vec3::new(0.0, 0.10, 0.0);
        let to: Vec<Vec3> = from.iter().map(|&p| p + Vec3::new(0.0, 0.08, 0.0)).collect();
        let body = Body { from: from.clone(), to: to.clone(), tris };

        let x = cloth.at.clone();
        let mut dx = vec![Vec3::new(0.0, -0.02, 0.0); x.len()];
        let stats = apply_body_wins_and_cloth_dat(&cloth, &body, &x, &mut dx, DatConfig::default());
        cloth.at.iter_mut().zip(&dx).for_each(|(p, d)| *p += *d);

        // Body animation is never perturbed.
        assert_eq!(body.from, from);
        assert_eq!(body.to, to);
        assert!(stats.body_clamped + stats.body_pushed > 0);
        assert_eq!(cloth.crossings(), 0);
        // No cloth vertex ends inside the sphere's final surface.
        let min_r = cloth
            .at
            .iter()
            .map(|p| p.distance(to_center))
            .fold(f32::INFINITY, f32::min);
        assert!(
            min_r >= radius - 0.005,
            "cloth penetrated rising ball: min_r={min_r:.4} < radius={radius:.4}"
        );
    }

    #[test]
    fn cloth_cloth_dat_prevents_sheet_crossing() {
        let g1 = flat_horizontal_sheet(0.16, 0.16, 0.08, 0.004);
        let g2 = flat_horizontal_sheet(0.16, 0.16, 0.08, -0.004);
        let mut cloth = Cloth::new();
        cloth.wear(&g1, &Fabric::SATIN);
        let second = cloth.wear(&g2, &Fabric::SATIN);
        let x = cloth.at.clone();
        let mut dx: Vec<Vec3> = (0..x.len())
            .map(|i| {
                if i < second {
                    Vec3::new(0.0, -0.05, 0.0)
                } else {
                    Vec3::new(0.0, 0.05, 0.0)
                }
            })
            .collect();

        let (clamped, min_frac) = truncate_cloth_cloth_dat(&cloth, &x, &mut dx, DatConfig::default());
        assert!(clamped > 0 && min_frac < 0.2, "clamped={clamped} min_frac={min_frac}");
        cloth.at.iter_mut().zip(&dx).for_each(|(p, d)| *p += *d);
        assert_eq!(cloth.crossings(), 0);
        let top_min_y = cloth.at[..second].iter().map(|p| p.y).fold(f32::INFINITY, f32::min);
        let bot_max_y = cloth.at[second..].iter().map(|p| p.y).fold(f32::NEG_INFINITY, f32::max);
        assert!(top_min_y > bot_max_y, "sheets crossed: top_min_y={top_min_y} <= bot_max_y={bot_max_y}");
    }

    #[test]
    fn square_on_ball_energy_drops_with_zero_crossings() {
        let g = flat_horizontal_sheet(0.24, 0.24, 0.06, 0.078);
        let mut cloth = Cloth::new();
        cloth.wear(&g, &Fabric::JERSEY);
        let radius = 0.07f32;
        let center = Vec3::new(0.0, 0.0, 0.0);
        let (verts, tris) = uv_sphere(center, radius, 12, 20);
        let body = Body { from: verts.clone(), to: verts.clone(), tris };

        let mut total_contact = 0usize;
        let mut first_e = 0.0;
        let mut last_e = 0.0;
        for step in 0..8 {
            let rep = nedo_step_descent(&mut cloth, &body, 1.0 / 60.0, 12, DatConfig::default());
            if step == 0 {
                first_e = rep.initial_energy;
            }
            last_e = rep.final_energy;
            total_contact += rep.body_clamped + rep.body_pushed;
            assert!(
                rep.final_energy < rep.initial_energy,
                "step {step} expected energy drop: {} -> {}",
                rep.initial_energy,
                rep.final_energy
            );
            assert_eq!(cloth.crossings(), 0, "step {step}");
        }
        let min_r = cloth
            .at
            .iter()
            .map(|p| p.distance(center))
            .fold(f32::INFINITY, f32::min);
        eprintln!(
            "square_on_ball (8 frames): step0 E={first_e:.6e}, last E={last_e:.6e}, contacts={total_contact}, min_r={min_r:.4} (R={radius:.4}), crossings={}",
            cloth.crossings(),
        );
        assert!(total_contact > 0, "expected cloth to contact the ball across 8 frames");
        assert_eq!(cloth.crossings(), 0);
        assert_eq!(body.to, verts);
        assert!(cloth.at.iter().all(|p| p.is_finite() && p.distance(center) >= radius - 0.002));
    }

    #[test]
    fn nedo_step_closed_loop_with_network_and_whole_transport() {
        let g1 = flat_horizontal_sheet(0.18, 0.18, 0.06, 0.12);
        let g2 = flat_horizontal_sheet(0.12, 0.12, 0.06, 0.20);
        let mut cloth = Cloth::new();
        cloth.wear(&g1, &Fabric::JERSEY);
        cloth.wear(&g2, &Fabric::LINEN);
        let (from, tris) = uv_sphere(Vec3::new(0.0, 0.0, 0.0), 0.06, 10, 16);
        let turn = bevy_math::Quat::from_rotation_y(0.08);
        let shift = Vec3::new(0.02, 0.01, -0.01);
        let to: Vec<Vec3> = from.iter().map(|&p| turn * p + shift).collect();
        let body = Body { from: from.clone(), to: to.clone(), tris };

        let mut net = NedoNet::new_deterministic(7);
        let mut weights = net.as_flat_weights().to_vec();
        weights[OFFSETS.dir1_b + 1] = -0.2;
        net = NedoNet::from_flat_weights(weights).unwrap();
        let graph = MeshGraph::from_cloth(&cloth);
        let mut history = NedoHistory::zeros(cloth.at.len(), graph.num_components(), DEFAULT_INITIAL_SCALE);

        let x0_mean: Vec3 = cloth.at.iter().sum::<Vec3>() / cloth.at.len() as f32;
        let rep = nedo_step(&mut cloth, &body, 1.0 / 300.0, 4, &net, &mut history, DatConfig::default());
        let x1_mean: Vec3 = cloth.at.iter().sum::<Vec3>() / cloth.at.len() as f32;

        assert!(rep.initial_energy.is_finite() && rep.final_energy.is_finite());
        assert!(cloth.at.iter().all(|p| p.is_finite()));
        assert!(cloth.speed.iter().all(|v| v.is_finite()));
        assert_eq!(cloth.crossings(), 0);
        assert_eq!(body.from, from);
        assert_eq!(body.to, to);
        // Rigid transport moved the garments along with the body.
        assert!((x1_mean - x0_mean).dot(shift) > 0.0);
    }

    #[test]
    fn update_hinge_creases_persists_sharp_linen_bend() {
        let g = sheet(0.18, 0.18, 0.03);
        let mut cloth = Cloth::new();
        cloth.wear(&g, &Fabric::LINEN);
        assert!(!cloth.hinge_elements().is_empty());
        assert!(cloth.hinge_elements().iter().all(|h| h.set == 0.0));
        // Fold all vertices on the upper half sharply along +Z by 90° to exceed linen's crease threshold.
        let mut x = cloth.at.clone();
        for p in &mut x {
            if p.y > 0.09 {
                let dy = p.y - 0.09;
                p.y = 0.09;
                p.z += dy;
            }
        }
        update_hinge_creases(&mut cloth, &x, 1.0 / 60.0);
        assert!(
            cloth.hinge_elements().iter().any(|h| h.set.abs() > 1.0e-5),
            "expected linen hinge to record non-zero plastic crease"
        );
    }

    /// Triangulated watertight mannequin matching `Measures::mannequin()` tube geometry
    /// with outward normals (half ring/segment resolution for fast CI runtime).
    fn mannequin_body() -> (crate::Measures, Body) {
        let measures = crate::Measures::mannequin();
        let mut verts = Vec::new();
        let mut tris = Vec::new();
        const SEGS: usize = 20;

        let mut add_tube = |rings: usize, sample: &dyn Fn(usize) -> (Vec3, bevy_math::Vec2, Vec3)| {
            let base = verts.len() as u32;
            let mut centers = Vec::with_capacity(rings);
            for r in 0..rings {
                let (c, rad, way) = sample(r);
                centers.push(c);
                let a = way.cross(Vec3::Z).normalize_or(Vec3::X);
                for k in 0..SEGS {
                    let (s, o) = (k as f32 / SEGS as f32 * std::f32::consts::TAU).sin_cos();
                    verts.push(c + a * (rad.x * o) + Vec3::Z * (rad.y * s));
                }
            }
            for r in 0..rings - 1 {
                let r0 = base + (r * SEGS) as u32;
                let r1 = r0 + SEGS as u32;
                for k in 0..SEGS {
                    let kn = (k + 1) % SEGS;
                    let (a, b, c, d) = (r0 + k as u32, r0 + kn as u32, r1 + k as u32, r1 + kn as u32);
                    // Outward winding: (c - a) x (b - a) ~ way x (way x a) = outward radial.
                    tris.push([a, c, b]);
                    tris.push([b, c, d]);
                }
            }
            let bot_c = verts.len() as u32;
            verts.push(centers[0]);
            let top_c = verts.len() as u32;
            verts.push(centers[rings - 1]);
            let top_row = base + ((rings - 1) * SEGS) as u32;
            for k in 0..SEGS {
                let kn = (k + 1) % SEGS;
                tris.push([bot_c, base + k as u32, base + kn as u32]);
                tris.push([top_c, top_row + kn as u32, top_row + k as u32]);
            }
        };

        // Torso (exact radii formula from `Measures::mannequin()`).
        add_tube(20, &|k| {
            let y = 0.84 + k as f32 * (79.0 * 0.0085 / 19.0);
            let waist = (-((y - 1.10) / 0.10f32).powi(2)).exp();
            let neck = ((y - 1.42) / 0.06).clamp(0.0, 1.0);
            (
                Vec3::Y * y,
                bevy_math::Vec2::new(0.165 - 0.030 * waist - 0.105 * neck, 0.115 - 0.02 * waist - 0.05 * neck),
                Vec3::Y,
            )
        });
        // Legs and arms.
        for side in [-1.0f32, 1.0f32] {
            add_tube(20, &|k| {
                let y = 0.06 + k as f32 * (99.0 * 0.0079 / 19.0);
                (Vec3::new(side * 0.095, y, 0.0), bevy_math::Vec2::splat(0.045 + 0.035 * y / 0.84), Vec3::Y)
            });
            add_tube(15, &|k| {
                let t = k as f32 / 14.0;
                (
                    Vec3::new(side * (0.17 + 0.50 * t), 1.40 - 0.30 * t, 0.0),
                    bevy_math::Vec2::splat(0.050 - 0.022 * t),
                    Vec3::new(side * 0.5, -0.3, 0.0),
                )
            });
        }

        let body = Body { from: verts.clone(), to: verts, tris };
        (measures, body)
    }

    #[test]
    fn standing_tshirt_nedo_drapes_with_zero_crossings_and_body_wins() {
        let (measures, body) = mannequin_body();
        let body_orig = body.from.clone();
        let design = crate::Design { edge: 0.04, ..crate::Design::default() };
        let sewn = design.cut(&measures);
        let mut cloth = Cloth::new();
        cloth.wear(&sewn, &Fabric::JERSEY);
        let n_verts = cloth.at.len();
        let n_tris = cloth.tris.len();
        assert!(n_verts > 100 && n_tris > 150, "unexpected t-shirt mesh: {n_verts}v {n_tris}t");
        assert_eq!(cloth.crossings(), 0, "initial sewn t-shirt should have zero crossings");

        let dt = 1.0 / 60.0;
        let cfg = DatConfig::default();
        let mut first_e = 0.0;
        let mut last_e = 0.0;
        let mut total_contacts = 0usize;
        let frames = 6usize;

        for step in 0..frames {
            let rep = nedo_step_descent(&mut cloth, &body, dt, 8, cfg);
            if step == 0 {
                first_e = rep.initial_energy;
            }
            last_e = rep.final_energy;
            total_contacts += rep.body_clamped + rep.body_pushed;
            assert!(
                rep.initial_energy.is_finite() && rep.final_energy.is_finite(),
                "step {step} non-finite energy: {} -> {}",
                rep.initial_energy,
                rep.final_energy
            );
            assert!(
                rep.final_energy < rep.initial_energy,
                "step {step} expected energy drop: {} -> {}",
                rep.initial_energy,
                rep.final_energy
            );
            assert_eq!(cloth.crossings(), 0, "step {step} crossings");
            assert_eq!(body.from, body_orig, "step {step} body.from mutated");
            assert_eq!(body.to, body_orig, "step {step} body.to mutated");
            assert!(cloth.at.iter().all(|p| p.is_finite()), "step {step} non-finite vertex");
        }

        // Also run one closed-loop NedoNet forward step on the draped garment.
        let graph = MeshGraph::from_cloth(&cloth);
        let mut history = NedoHistory::zeros(n_verts, graph.num_components(), DEFAULT_INITIAL_SCALE);
        let mut net = NedoNet::new_deterministic(1070);
        let mut weights = net.as_flat_weights().to_vec();
        weights[OFFSETS.dir1_b + 1] = -0.1;
        net = NedoNet::from_flat_weights(weights).unwrap();
        let net_rep = nedo_step(&mut cloth, &body, dt, 2, &net, &mut history, cfg);
        assert!(net_rep.initial_energy.is_finite() && net_rep.final_energy.is_finite());
        assert_eq!(cloth.crossings(), 0, "post-NedoNet crossings");
        assert_eq!(body.from, body_orig);
        assert_eq!(body.to, body_orig);
        assert!(cloth.at.iter().all(|p| p.is_finite()));
        assert!(cloth.speed.iter().all(|v| v.is_finite()));

        let (min_y, max_y, max_xz) = cloth.at.iter().fold(
            (f32::INFINITY, f32::NEG_INFINITY, 0.0f32),
            |(lo, hi, rxz), p| (lo.min(p.y), hi.max(p.y), rxz.max(p.x.hypot(p.z))),
        );
        eprintln!(
            "standing_tshirt: verts={n_verts} tris={n_tris} body_tris={} frames={frames} E0={first_e:.6e} Eend={last_e:.6e} contacts={total_contacts} y=[{min_y:.3},{max_y:.3}] max_xz={max_xz:.3} crossings={}",
            body.tris.len(),
            cloth.crossings(),
        );
        assert!(
            min_y > 0.70 && max_y < 1.80 && max_xz < 0.90,
            "t-shirt exploded or fell off: y=[{min_y:.3},{max_y:.3}] max_xz={max_xz:.3}"
        );
    }

    #[test]
    fn nedo_weights_codec_round_trip_and_rejects_malformed() {
        let net = NedoNet::new_deterministic(1070);
        let bytes = net.to_bytes();
        assert_eq!(bytes.len(), NEDO_WEIGHTS_BYTES);
        assert_eq!(&bytes[0..8], b"NEDO0001");

        // Bit-exact round-trip.
        let decoded = NedoNet::from_bytes(&bytes).expect("valid NEDO0001 buffer");
        assert_eq!(decoded.param_count(), NEDO_PARAM_COUNT);
        for (a, b) in net.as_flat_weights().iter().zip(decoded.as_flat_weights()) {
            assert_eq!(a.to_bits(), b.to_bits());
        }

        // Truncated header / payload / trailing byte.
        assert!(NedoNet::from_bytes(&bytes[..16]).is_err());
        assert!(NedoNet::from_bytes(&bytes[..NEDO_WEIGHTS_BYTES - 4]).is_err());
        let mut with_extra = bytes.clone();
        with_extra.push(0);
        assert!(NedoNet::from_bytes(&with_extra).is_err());

        // Bad magic.
        let mut bad_magic = bytes.clone();
        bad_magic[0..8].copy_from_slice(b"NEDO9999");
        assert!(NedoNet::from_bytes(&bad_magic).is_err());

        // Wrong header metadata fields.
        for (off, bad_val) in [
            (8usize, 2u32),
            (12, (NEDO_PARAM_COUNT + 1) as u32),
            (16, 10),
            (20, 64),
            (24, 4),
            (28, 2),
        ] {
            let mut bad = bytes.clone();
            bad[off..off + 4].copy_from_slice(&bad_val.to_le_bytes());
            assert!(NedoNet::from_bytes(&bad).is_err(), "expected error for header offset {off}");
        }

        // Reject NaN, +Inf, -Inf.
        for non_finite in [f32::NAN, f32::INFINITY, f32::NEG_INFINITY] {
            let mut bad = bytes.clone();
            bad[NEDO_HEADER_BYTES..NEDO_HEADER_BYTES + 4].copy_from_slice(&non_finite.to_le_bytes());
            assert!(NedoNet::from_bytes(&bad).is_err(), "expected error for {non_finite}");
        }
    }

    #[test]
    fn nedo_forward_into_matches_forward_and_reuses_scratch() {
        let (measures, _body) = mannequin_body();
        let sewn = crate::Design { edge: 0.04, ..crate::Design::default() }.cut(&measures);
        let mut cloth = Cloth::new();
        cloth.wear(&sewn, &Fabric::JERSEY);
        let graph = MeshGraph::from_cloth(&cloth);
        let n = cloth.at.len();

        let mut net = NedoNet::new_deterministic(2026);
        let mut weights = net.as_flat_weights().to_vec();
        let tail = weights.len() - (3 * 96 + 3);
        for (i, w) in weights[tail..].iter_mut().enumerate() {
            *w = (i as f32 * 0.41).sin() * 0.1;
        }
        let dir1_off = weights.len() - (96 * 96 + 96 + 3 * 96 + 3) - (3 * 96 + 3);
        for (i, w) in weights[dir1_off..dir1_off + 3 * 96 + 3].iter_mut().enumerate() {
            *w = (i as f32 * 0.29).cos() * 0.1;
        }
        net = NedoNet::from_flat_weights(weights).unwrap();

        let pinned: Vec<bool> = (0..n).map(|i| i % 37 == 0).collect();
        let grad: Vec<Vec3> = (0..n)
            .map(|i| Vec3::new((i as f32 * 0.17).sin(), (i as f32 * 0.31).cos(), (i as f32 * 0.47).sin()))
            .collect();
        let base_hist = NedoHistory {
            last_gradient: grad.iter().map(|g| *g * 0.5).collect(),
            last_update: grad.iter().map(|g| *g * 1.0e-4).collect(),
            log_scale: vec![Vec3::new(-9.2, -8.8, -9.5); graph.num_components()],
        };

        // Bit-exact check between allocating `forward` and zero-alloc `forward_into`.
        let step_alloc = net.forward(&grad, &base_hist, &pinned, &graph);
        let mut hist_reuse = base_hist.clone();
        let mut scratch = NedoScratch::new();
        let mut moves_reuse = vec![Vec3::ZERO; n];
        net.forward_into(&grad, &mut hist_reuse, &pinned, &graph, &mut scratch, &mut moves_reuse);
        for i in 0..n {
            assert_eq!(moves_reuse[i].x.to_bits(), step_alloc.moves[i].x.to_bits());
            assert_eq!(moves_reuse[i].y.to_bits(), step_alloc.moves[i].y.to_bits());
            assert_eq!(moves_reuse[i].z.to_bits(), step_alloc.moves[i].z.to_bits());
            assert_eq!(scratch.directions[i].x.to_bits(), step_alloc.directions[i].x.to_bits());
        }
        assert_eq!(scratch.alpha, step_alloc.alpha);
        assert_eq!(hist_reuse.log_scale, step_alloc.history.log_scale);
        assert_eq!(hist_reuse.last_gradient, step_alloc.history.last_gradient);
        assert_eq!(hist_reuse.last_update, step_alloc.history.last_update);

        // Micro-timing + accuracy oracle: original scalar f64 dot-product vs packed f64 tiled vs packed f32 tiled.
        let linear_f64_dot = |weights: &[f32], input: &[f64], rows: usize, (w_off, b_off, out_d, in_d): (usize, usize, usize, usize), out: &mut [f64]| {
            let wt = &weights[w_off..w_off + out_d * in_d];
            let bs = &weights[b_off..b_off + out_d];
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
        };
        let linear_f64_packed = |packed: &[f32], weights: &[f32], input: &[f64], rows: usize, (w_off, b_off, out_d, in_d): (usize, usize, usize, usize), out: &mut [f64]| {
            let wt = &packed[w_off..w_off + in_d * out_d];
            let bs = &weights[b_off..b_off + out_d];
            if out_d >= 16 && out_d.is_multiple_of(16) {
                let tiles = rows / 4;
                for t in 0..tiles {
                    let r0 = t * 4;
                    let x0 = &input[r0 * in_d..(r0 + 1) * in_d];
                    let x1 = &input[(r0 + 1) * in_d..(r0 + 2) * in_d];
                    let x2 = &input[(r0 + 2) * in_d..(r0 + 3) * in_d];
                    let x3 = &input[(r0 + 3) * in_d..(r0 + 4) * in_d];
                    let mut o0 = 0usize;
                    while o0 < out_d {
                        let mut b_arr = [0.0f64; 16];
                        for j in 0..16 {
                            b_arr[j] = f64::from(bs[o0 + j]);
                        }
                        let mut acc = [b_arr; 4];
                        for c in 0..in_d {
                            let w_c = &wt[c * out_d + o0..c * out_d + o0 + 16];
                            let (v0, v1, v2, v3) = (x0[c], x1[c], x2[c], x3[c]);
                            for j in 0..16 {
                                let wv = f64::from(w_c[j]);
                                acc[0][j] += v0 * wv;
                                acc[1][j] += v1 * wv;
                                acc[2][j] += v2 * wv;
                                acc[3][j] += v3 * wv;
                            }
                        }
                        for rr in 0..4 {
                            out[(r0 + rr) * out_d + o0..(r0 + rr) * out_d + o0 + 16]
                                .copy_from_slice(&acc[rr]);
                        }
                        o0 += 16;
                    }
                }
                for r in (tiles * 4)..rows {
                    let xr = &input[r * in_d..(r + 1) * in_d];
                    let yr = &mut out[r * out_d..(r + 1) * out_d];
                    for o in 0..out_d {
                        yr[o] = f64::from(bs[o]);
                    }
                    for c in 0..in_d {
                        let wc = &wt[c * out_d..(c + 1) * out_d];
                        let xv = xr[c];
                        for o in 0..out_d {
                            yr[o] += xv * f64::from(wc[o]);
                        }
                    }
                }
                return;
            }
            for r in 0..rows {
                let xr = &input[r * in_d..(r + 1) * in_d];
                let yr = &mut out[r * out_d..(r + 1) * out_d];
                for o in 0..out_d {
                    yr[o] = f64::from(bs[o]);
                }
                for c in 0..in_d {
                    let wc = &wt[c * out_d..(c + 1) * out_d];
                    let xv = xr[c];
                    for o in 0..out_d {
                        yr[o] += xv * f64::from(wc[o]);
                    }
                }
            }
        };
        let ln_f64 = |weights: &[f32], input: &[f64], rows: usize, width: usize, w_off: usize, b_off: usize, out: &mut [f64]| {
            let gamma = &weights[w_off..w_off + width];
            let beta = &weights[b_off..b_off + width];
            let inv_w = 1.0 / width as f64;
            for r in 0..rows {
                let x = &input[r * width..(r + 1) * width];
                let y = &mut out[r * width..(r + 1) * width];
                let mean: f64 = x.iter().sum::<f64>() * inv_w;
                let var: f64 = x.iter().map(|&v| (v - mean) * (v - mean)).sum::<f64>() * inv_w;
                let inv_std = 1.0 / (var + 1.0e-5_f64).sqrt();
                for c in 0..width {
                    y[c] = (x[c] - mean) * inv_std * f64::from(gamma[c]) + f64::from(beta[c]);
                }
            }
        };
        let run_f64_ref = |use_packed: bool, hist: &NedoHistory| -> (Vec<Vec3>, Vec<Vec3>, Vec<f32>, Vec<Vec3>) {
            let nc = graph.num_components();
            let mut raw_grad = vec![Vec3::ZERO; n];
            for i in 0..n {
                raw_grad[i] = if pinned[i] { Vec3::ZERO } else { grad[i] };
            }
            let (mut peak, mut fc, mut sq, mut rms) = (vec![0.0; nc], vec![0u64; nc], vec![0.0; nc], vec![0.0; nc]);
            component_free_rms_into(&raw_grad, &pinned, &graph.component_ids, nc, &mut peak, &mut fc, &mut sq, &mut rms);
            let mut feats = vec![0.0f64; n * NEDO_IN_FEATURES];
            for i in 0..n {
                let cid = graph.component_ids[i] as usize;
                let r = rms[cid];
                let ls = hist.log_scale[cid];
                let us = [f64::from(ls.x).exp().max(F32_TINY), f64::from(ls.y).exp().max(F32_TINY), f64::from(ls.z).exp().max(F32_TINY)];
                let lg = if pinned[i] { Vec3::ZERO } else { hist.last_gradient[i] };
                let lu = if pinned[i] { Vec3::ZERO } else { hist.last_update[i] };
                let base = i * NEDO_IN_FEATURES;
                let rg = raw_grad[i];
                feats[base] = soft_clip(f64::from(rg.x) / r);
                feats[base + 1] = soft_clip(f64::from(rg.y) / r);
                feats[base + 2] = soft_clip(f64::from(rg.z) / r);
                feats[base + 3] = soft_clip(f64::from(lg.x) / r);
                feats[base + 4] = soft_clip(f64::from(lg.y) / r);
                feats[base + 5] = soft_clip(f64::from(lg.z) / r);
                feats[base + 6] = soft_clip(f64::from(lu.x) / us[0]);
                feats[base + 7] = soft_clip(f64::from(lu.y) / us[1]);
                feats[base + 8] = soft_clip(f64::from(lu.z) / us[2]);
            }
            let w = NEDO_WIDTH;
            let mlp = 4 * w;
            let (mut h, mut tw, mut tw2, mut tm) = (vec![0.0; n * w], vec![0.0; n * w], vec![0.0; n * w], vec![0.0; n * mlp]);
            let lin = |inp: &[f64], rows: usize, spec: (usize, usize, usize, usize), out: &mut [f64]| {
                if use_packed {
                    linear_f64_packed(&net.packed_f32, &net.weights, inp, rows, spec, out);
                } else {
                    linear_f64_dot(&net.weights, inp, rows, spec, out);
                }
            };
            lin(&feats, n, (OFFSETS.enc0_w, OFFSETS.enc0_b, w, NEDO_IN_FEATURES), &mut tw);
            tw.iter_mut().for_each(|v| *v = silu_f64(*v));
            lin(&tw, n, (OFFSETS.enc1_w, OFFSETS.enc1_b, w, w), &mut h);
            ln_f64(&net.weights, &h, n, w, OFFSETS.b_ln1_w, OFFSETS.b_ln1_b, &mut tw);
            graph.neighbor_mean_f64(&tw, w, &mut tw2);
            lin(&tw2, n, (OFFSETS.b_proj_w, OFFSETS.b_proj_b, w, w), &mut tw);
            for i in 0..h.len() { h[i] += tw[i]; }
            ln_f64(&net.weights, &h, n, w, OFFSETS.b_ln2_w, OFFSETS.b_ln2_b, &mut tw);
            lin(&tw, n, (OFFSETS.b_mlp0_w, OFFSETS.b_mlp0_b, mlp, w), &mut tm);
            tm.iter_mut().for_each(|v| *v = gelu_exact_f64(*v));
            lin(&tm, n, (OFFSETS.b_mlp1_w, OFFSETS.b_mlp1_b, w, mlp), &mut tw);
            for i in 0..h.len() { h[i] += tw[i]; }
            ln_f64(&net.weights, &h, n, w, OFFSETS.out_ln_w, OFFSETS.out_ln_b, &mut tw);
            lin(&tw, n, (OFFSETS.dir0_w, OFFSETS.dir0_b, w, w), &mut tw2);
            tw2.iter_mut().for_each(|v| *v = silu_f64(*v));
            let mut dr = vec![0.0; n * 3];
            lin(&tw2, n, (OFFSETS.dir1_w, OFFSETS.dir1_b, 3, w), &mut dr);
            let dirs: Vec<Vec3> = (0..n).map(|i| Vec3::new(dr[i * 3].tanh() as f32, dr[i * 3 + 1].tanh() as f32, dr[i * 3 + 2].tanh() as f32)).collect();
            let mut pooled = vec![0.0; nc * w];
            for i in 0..n {
                let cid = graph.component_ids[i] as usize;
                for c in 0..w { pooled[cid * w + c] += tw[i * w + c]; }
            }
            for cid in 0..nc {
                let len = f64::from(graph.component_lengths[cid].max(1));
                for c in 0..w { pooled[cid * w + c] /= len; }
            }
            let (mut sh, mut sr) = (vec![0.0; nc * w], vec![0.0; nc * 3]);
            lin(&pooled, nc, (OFFSETS.scl0_w, OFFSETS.scl0_b, w, w), &mut sh);
            sh.iter_mut().for_each(|v| *v = silu_f64(*v));
            lin(&sh, nc, (OFFSETS.scl1_w, OFFSETS.scl1_b, 3, w), &mut sr);
            let mut new_ls = Vec::with_capacity(nc);
            let mut alpha = Vec::with_capacity(nc);
            for cid in 0..nc {
                let prev = hist.log_scale[cid];
                let ctrl = [2.0 * (sr[cid * 3] / 2.0).tanh() - 1.0, 2.0 * (sr[cid * 3 + 1] / 2.0).tanh() - 1.0, 2.0 * (sr[cid * 3 + 2] / 2.0).tanh() - 1.0];
                let ls = Vec3::new((prev.x + ctrl[0] as f32).max(MIN_LOG_SCALE), (prev.y + ctrl[1] as f32).max(MIN_LOG_SCALE), (prev.z + ctrl[2] as f32).max(MIN_LOG_SCALE));
                new_ls.push(ls);
                alpha.push(((ls.x + ls.y + ls.z) / 3.0).exp());
            }
            let moves: Vec<Vec3> = (0..n).map(|i| { let ls = new_ls[graph.component_ids[i] as usize]; Vec3::new(ls.x.exp(), ls.y.exp(), ls.z.exp()) * dirs[i] }).collect();
            (moves, dirs, alpha, new_ls)
        };

        let (ref_moves, ref_dirs, ref_alpha, ref_ls) = run_f64_ref(false, &base_hist);
        let max_v3 = |a: &[Vec3], b: &[Vec3]| a.iter().zip(b).map(|(x, y)| (*x - *y).abs().max_element()).fold(0.0f32, f32::max);
        let diff_moves = max_v3(&moves_reuse, &ref_moves);
        let diff_dirs = max_v3(&scratch.directions, &ref_dirs);
        let diff_alpha = scratch.alpha.iter().zip(&ref_alpha).map(|(x, y)| (*x - *y).abs()).fold(0.0f32, f32::max);
        let diff_ls = max_v3(&hist_reuse.log_scale, &ref_ls);
        assert!(diff_moves < 1.0e-5, "moves diff {diff_moves:.3e}");
        assert!(diff_dirs < 1.0e-5, "dirs diff {diff_dirs:.3e}");
        assert!(diff_alpha < 1.0e-5, "alpha diff {diff_alpha:.3e}");
        assert!(diff_ls < 1.0e-5, "log_scale diff {diff_ls:.3e}");

        // Compare scalar f64 dot vs scalar f32 tiled vs SIMD f32 (production) + stage profile breakdown.
        let iters = 40usize;
        let mut sink = 0.0f32;
        let t0 = std::time::Instant::now();
        for _ in 0..iters {
            let (m, _, _, _) = run_f64_ref(false, &base_hist);
            sink += m[0].x;
        }
        let f64_dot_ms = t0.elapsed().as_secs_f64() * 1000.0;

        let t1 = std::time::Instant::now();
        let w = NEDO_WIDTH;
        let mlp = 4 * w;
        for _ in 0..iters {
            linear_rows_scalar_tiled(&scratch.features, n, &net.packed_f32[OFFSETS.enc0_w..OFFSETS.enc0_w + NEDO_IN_FEATURES * w], &net.weights[OFFSETS.enc0_b..OFFSETS.enc0_b + w], w, NEDO_IN_FEATURES, &mut scratch.tmp_w);
            linear_rows_scalar_tiled(&scratch.tmp_w, n, &net.packed_f32[OFFSETS.enc1_w..OFFSETS.enc1_w + w * w], &net.weights[OFFSETS.enc1_b..OFFSETS.enc1_b + w], w, w, &mut scratch.h);
            linear_rows_scalar_tiled(&scratch.tmp_w2, n, &net.packed_f32[OFFSETS.b_proj_w..OFFSETS.b_proj_w + w * w], &net.weights[OFFSETS.b_proj_b..OFFSETS.b_proj_b + w], w, w, &mut scratch.tmp_w);
            linear_rows_scalar_tiled(&scratch.tmp_w, n, &net.packed_f32[OFFSETS.b_mlp0_w..OFFSETS.b_mlp0_w + w * mlp], &net.weights[OFFSETS.b_mlp0_b..OFFSETS.b_mlp0_b + mlp], mlp, w, &mut scratch.tmp_mlp);
            linear_rows_scalar_tiled(&scratch.tmp_mlp, n, &net.packed_f32[OFFSETS.b_mlp1_w..OFFSETS.b_mlp1_w + mlp * w], &net.weights[OFFSETS.b_mlp1_b..OFFSETS.b_mlp1_b + w], w, mlp, &mut scratch.tmp_w);
            linear_rows_scalar_tiled(&scratch.tmp_w, n, &net.packed_f32[OFFSETS.dir0_w..OFFSETS.dir0_w + w * w], &net.weights[OFFSETS.dir0_b..OFFSETS.dir0_b + w], w, w, &mut scratch.tmp_w2);
            sink += scratch.tmp_w2[0];
        }
        let scalar_gemm_ms = t1.elapsed().as_secs_f64() * 1000.0;

        let t_simd_g = std::time::Instant::now();
        for _ in 0..iters {
            net.linear_rows(&scratch.features, n, (OFFSETS.enc0_w, OFFSETS.enc0_b, w, NEDO_IN_FEATURES), &mut scratch.tmp_w);
            net.linear_rows(&scratch.tmp_w, n, (OFFSETS.enc1_w, OFFSETS.enc1_b, w, w), &mut scratch.h);
            net.linear_rows(&scratch.tmp_w2, n, (OFFSETS.b_proj_w, OFFSETS.b_proj_b, w, w), &mut scratch.tmp_w);
            net.linear_rows(&scratch.tmp_w, n, (OFFSETS.b_mlp0_w, OFFSETS.b_mlp0_b, mlp, w), &mut scratch.tmp_mlp);
            net.linear_rows(&scratch.tmp_mlp, n, (OFFSETS.b_mlp1_w, OFFSETS.b_mlp1_b, w, mlp), &mut scratch.tmp_w);
            net.linear_rows(&scratch.tmp_w, n, (OFFSETS.dir0_w, OFFSETS.dir0_b, w, w), &mut scratch.tmp_w2);
            sink += scratch.tmp_w2[0];
        }
        let simd_gemm_ms = t_simd_g.elapsed().as_secs_f64() * 1000.0;

        #[cfg(target_arch = "aarch64")]
        {
            let (mut old_best, mut new_best) = (f64::MAX, f64::MAX);
            for _ in 0..3 {
                let t_old = std::time::Instant::now();
                for _ in 0..iters {
                    linear_rows_neon(&scratch.features, n, &net.packed_f32[OFFSETS.enc0_w..OFFSETS.enc0_w + NEDO_IN_FEATURES * w], &net.weights[OFFSETS.enc0_b..OFFSETS.enc0_b + w], w, NEDO_IN_FEATURES, &mut scratch.tmp_w);
                    linear_rows_neon(&scratch.tmp_w, n, &net.packed_f32[OFFSETS.enc1_w..OFFSETS.enc1_w + w * w], &net.weights[OFFSETS.enc1_b..OFFSETS.enc1_b + w], w, w, &mut scratch.h);
                    linear_rows_neon(&scratch.tmp_w2, n, &net.packed_f32[OFFSETS.b_proj_w..OFFSETS.b_proj_w + w * w], &net.weights[OFFSETS.b_proj_b..OFFSETS.b_proj_b + w], w, w, &mut scratch.tmp_w);
                    linear_rows_neon(&scratch.tmp_w, n, &net.packed_f32[OFFSETS.b_mlp0_w..OFFSETS.b_mlp0_w + w * mlp], &net.weights[OFFSETS.b_mlp0_b..OFFSETS.b_mlp0_b + mlp], mlp, w, &mut scratch.tmp_mlp);
                    linear_rows_neon(&scratch.tmp_mlp, n, &net.packed_f32[OFFSETS.b_mlp1_w..OFFSETS.b_mlp1_w + mlp * w], &net.weights[OFFSETS.b_mlp1_b..OFFSETS.b_mlp1_b + w], w, mlp, &mut scratch.tmp_w);
                    linear_rows_neon(&scratch.tmp_w, n, &net.packed_f32[OFFSETS.dir0_w..OFFSETS.dir0_w + w * w], &net.weights[OFFSETS.dir0_b..OFFSETS.dir0_b + w], w, w, &mut scratch.tmp_w2);
                    sink += scratch.tmp_w2[0];
                }
                old_best = old_best.min(t_old.elapsed().as_secs_f64() * 1000.0);

                let t_new = std::time::Instant::now();
                for _ in 0..iters {
                    net.linear_rows(&scratch.features, n, (OFFSETS.enc0_w, OFFSETS.enc0_b, w, NEDO_IN_FEATURES), &mut scratch.tmp_w);
                    net.linear_rows(&scratch.tmp_w, n, (OFFSETS.enc1_w, OFFSETS.enc1_b, w, w), &mut scratch.h);
                    net.linear_rows(&scratch.tmp_w2, n, (OFFSETS.b_proj_w, OFFSETS.b_proj_b, w, w), &mut scratch.tmp_w);
                    net.linear_rows(&scratch.tmp_w, n, (OFFSETS.b_mlp0_w, OFFSETS.b_mlp0_b, mlp, w), &mut scratch.tmp_mlp);
                    net.linear_rows(&scratch.tmp_mlp, n, (OFFSETS.b_mlp1_w, OFFSETS.b_mlp1_b, w, mlp), &mut scratch.tmp_w);
                    net.linear_rows(&scratch.tmp_w, n, (OFFSETS.dir0_w, OFFSETS.dir0_b, w, w), &mut scratch.tmp_w2);
                    sink += scratch.tmp_w2[0];
                }
                new_best = new_best.min(t_new.elapsed().as_secs_f64() * 1000.0);
            }
            eprintln!(
                "ABBA (min of 3): old_neon={:.3} ms/it -> safe_blocked_4t={:.3} ms/it ({:.2}x)",
                old_best / iters as f64,
                new_best / iters as f64,
                old_best / new_best.max(1.0e-9)
            );
        }

        let t_act = std::time::Instant::now();
        for _ in 0..iters {
            apply_silu_f32(&mut scratch.tmp_w);
            apply_gelu_f32(&mut scratch.tmp_mlp);
            apply_silu_f32(&mut scratch.tmp_w2);
            sink += scratch.tmp_mlp[0];
        }
        let act_ms = t_act.elapsed().as_secs_f64() * 1000.0;

        let t_ln = std::time::Instant::now();
        for _ in 0..iters {
            net.layer_norm_rows(&scratch.h, n, w, OFFSETS.b_ln1_w, OFFSETS.b_ln1_b, &mut scratch.tmp_w);
            net.layer_norm_rows(&scratch.h, n, w, OFFSETS.b_ln2_w, OFFSETS.b_ln2_b, &mut scratch.tmp_w);
            net.layer_norm_rows(&scratch.h, n, w, OFFSETS.out_ln_w, OFFSETS.out_ln_b, &mut scratch.tmp_w);
            sink += scratch.tmp_w[0];
        }
        let ln_ms = t_ln.elapsed().as_secs_f64() * 1000.0;

        let t_nb = std::time::Instant::now();
        for _ in 0..iters {
            graph.neighbor_mean_f32(&scratch.tmp_w, w, &mut scratch.tmp_w2);
            sink += scratch.tmp_w2[0];
        }
        let nb_ms = t_nb.elapsed().as_secs_f64() * 1000.0;

        // Verify fast_exp_f32 / silu_f32 / gelu_exact_f32 bounds on [-10, 10].
        let mut max_exp_rel = 0.0f64;
        let mut max_gelu_abs = 0.0f64;
        let mut max_silu_abs = 0.0f64;
        for i in 0..=4000 {
            let x = -10.0f32 + 20.0 * (i as f32 / 4000.0);
            let ex = f64::from(x).exp();
            max_exp_rel = max_exp_rel.max((f64::from(fast_exp_f32(x)) - ex).abs() / ex.max(1.0e-30));
            max_gelu_abs = max_gelu_abs.max((f64::from(gelu_exact_f32(x)) - gelu_exact_f64(f64::from(x))).abs());
            max_silu_abs = max_silu_abs.max((f64::from(silu_f32(x)) - silu_f64(f64::from(x))).abs());
        }
        assert!(max_exp_rel < 1.0e-6 && max_gelu_abs < 1.0e-6 && max_silu_abs < 1.5e-6);

        let t2 = std::time::Instant::now();
        let mut h_b = base_hist;
        for _ in 0..iters {
            net.forward_into(&grad, &mut h_b, &pinned, &graph, &mut scratch, &mut moves_reuse);
            sink += moves_reuse[0].x;
        }
        let total_ms = t2.elapsed().as_secs_f64() * 1000.0;
        let backend = {
            #[cfg(target_arch = "x86_64")]
            {
                if std::arch::is_x86_feature_detected!("avx2") && std::arch::is_x86_feature_detected!("fma") {
                    "avx2+fma"
                } else {
                    "scalar_tiled"
                }
            }
            #[cfg(target_arch = "aarch64")]
            { "neon" }
            #[cfg(not(any(target_arch = "x86_64", target_arch = "aarch64")))]
            { "scalar_tiled" }
        };
        assert!(sink.is_finite());
        eprintln!(
            "nedo_simd_bench ({backend}): verts={n} iters={iters} f64_dot={:.3}ms/it f32_total={:.3}ms/it ({:.2}x) | gemm_scalar={:.3} gemm_simd={:.3} ({:.2}x) act={:.3} ln={:.3} nb={:.3} ms/it | fast_err=(exp_rel={max_exp_rel:.2e},gelu={max_gelu_abs:.2e},silu={max_silu_abs:.2e}) | max_diff=(moves={diff_moves:.3e},dirs={diff_dirs:.3e},alpha={diff_alpha:.3e},ls={diff_ls:.3e})",
            f64_dot_ms / iters as f64,
            total_ms / iters as f64,
            f64_dot_ms / total_ms.max(1.0e-9),
            scalar_gemm_ms / iters as f64,
            simd_gemm_ms / iters as f64,
            scalar_gemm_ms / simd_gemm_ms.max(1.0e-9),
            act_ms / iters as f64,
            ln_ms / iters as f64,
            nb_ms / iters as f64,
        );
    }

    #[cfg(target_arch = "aarch64")]
    #[test]
    fn linear_rows_safe_blocked_matches_scalar_edge_shapes() {
        for (rows, in_d, out_d) in [
            (0, 9, 16),
            (1, 9, 16),
            (3, 128, 16),
            (4, 129, 32),
            (5, 96, 96),
            (31, 96, 96),
            (32, 129, 96),
            (33, 257, 96),
            (67, 384, 96),
        ] {
            let input: Vec<f32> = (0..rows * in_d).map(|i| ((i * 37 % 97) as f32 - 48.0) * 0.01).collect();
            let wt: Vec<f32> = (0..in_d * out_d).map(|i| ((i * 53 % 89) as f32 - 44.0) * 0.01).collect();
            let bs: Vec<f32> = (0..out_d).map(|i| (i as f32 - 8.0) * 0.003).collect();
            let mut ref_out = vec![0.0f32; rows * out_d];
            let mut fast_out = vec![0.0f32; rows * out_d];
            linear_rows_scalar_tiled(&input, rows, &wt, &bs, out_d, in_d, &mut ref_out);
            linear_rows_safe_blocked(&input, rows, &wt, &bs, out_d, in_d, &mut fast_out);
            let max_d = ref_out.iter().zip(&fast_out).map(|(a, b)| (a - b).abs()).fold(0.0f32, f32::max);
            assert!(max_d < 1e-5, "rows={rows} in_d={in_d} out_d={out_d} max_d={max_d}");
        }
    }
}
