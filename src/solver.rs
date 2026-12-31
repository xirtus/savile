// This Source Code Form is subject to the terms of the Mozilla Public
// License, v. 2.0. If a copy of the MPL was not distributed with this
// file, You can obtain one at https://mozilla.org/MPL/2.0/.

//! Cloth that hangs, folds, rubs and never passes through itself.

use crate::near::{Tree, between_edges, box_box_dist_sq, box_point_dist_sq, on_triangle, pierces};
use crate::pattern::Sewn;
use bevy_math::{Mat3, Quat, Vec2, Vec3};
use std::collections::HashMap;
use std::sync::atomic::{AtomicUsize, Ordering};

/// What a cloth is like, in the units a cloth lab uses.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Fabric {
    /// kg/m².
    pub weight: f32,
    /// N/m along the weft, along the warp, and across the bias.
    pub pull: [f32; 3],
    /// Bending stiffness, N·m.
    pub bend: f32,
    /// How thick it lies on itself, m.
    pub thick: f32,
    /// On skin, and on cloth.
    pub rub: [f32; 2],
    /// Bent sharper than this (1/m) it keeps part of the bend, up to this share.
    pub crease: [f32; 2],
}

impl Fabric {
    /// Single jersey of a T-shirt: 180 g/m², gives in every direction.
    pub const JERSEY: Self = Self { weight: 0.18, pull: [120.0, 180.0, 30.0], bend: 4.0e-6, thick: 0.0012, rub: [0.35, 0.35], crease: [400.0, 0.1] };
    /// Washed linen: creases sharply, holds a fold.
    pub const LINEN: Self = Self { weight: 0.19, pull: [1500.0, 1500.0, 25.0], bend: 1.6e-5, thick: 0.0010, rub: [0.3, 0.35], crease: [45.0, 0.65] };
    /// Cotton twill of work trousers.
    pub const TWILL: Self = Self { weight: 0.28, pull: [2500.0, 3000.0, 60.0], bend: 3.2e-5, thick: 0.0014, rub: [0.35, 0.4], crease: [90.0, 0.45] };
    /// Padded shell of a jacket for the snow.
    pub const SHELL: Self = Self { weight: 0.40, pull: [1500.0, 1800.0, 60.0], bend: 9.0e-5, thick: 0.0045, rub: [0.25, 0.35], crease: [300.0, 0.2] };
    /// Silk satin: light, limp and slippery.
    pub const SATIN: Self = Self { weight: 0.09, pull: [1200.0, 1500.0, 8.0], bend: 1.5e-6, thick: 0.0006, rub: [0.15, 0.15], crease: [300.0, 0.15] };
    /// Milled wool, near to felt.
    pub const WOOL: Self = Self { weight: 0.34, pull: [700.0, 900.0, 90.0], bend: 6.0e-5, thick: 0.0026, rub: [0.45, 0.5], crease: [500.0, 0.1] };
    /// Hand-knitted sweater: thick, springy, gives a lot.
    pub const KNIT: Self = Self { weight: 0.42, pull: [60.0, 90.0, 25.0], bend: 9.0e-5, thick: 0.0042, rub: [0.5, 0.55], crease: [900.0, 0.0] };
    /// Brushed sweatshirt fleece.
    pub const FLEECE: Self = Self { weight: 0.34, pull: [260.0, 380.0, 60.0], bend: 5.0e-5, thick: 0.0028, rub: [0.4, 0.45], crease: [600.0, 0.05] };
    /// Rigid 13 oz denim, washed.
    pub const DENIM: Self = Self { weight: 0.42, pull: [3000.0, 4000.0, 140.0], bend: 9.0e-5, thick: 0.0018, rub: [0.4, 0.45], crease: [70.0, 0.5] };
    /// Denim with a little spandex in the weft, so that it gives round the leg and not along it: the
    /// usual test hangs 1.36 kg on 5 cm of cloth, and it grows by about a quarter.
    pub const STRETCH_DENIM: Self = Self { weight: 0.36, pull: [1050.0, 3600.0, 110.0], bend: 5.5e-5, thick: 0.0014, rub: [0.45, 0.45], crease: [90.0, 0.4] };
    pub const CORDUROY: Self = Self { weight: 0.36, pull: [2000.0, 2600.0, 80.0], bend: 6.0e-5, thick: 0.0024, rub: [0.45, 0.5], crease: [150.0, 0.25] };
    /// Rayon challis: heavy for how thin it is, so it falls close.
    pub const RAYON: Self = Self { weight: 0.14, pull: [900.0, 1200.0, 10.0], bend: 2.2e-6, thick: 0.0007, rub: [0.2, 0.25], crease: [120.0, 0.35] };
    /// Shirting: crisp, ironed.
    pub const POPLIN: Self = Self { weight: 0.12, pull: [1800.0, 2200.0, 35.0], bend: 1.1e-5, thick: 0.0007, rub: [0.3, 0.3], crease: [70.0, 0.4] };
    pub const VELVET: Self = Self { weight: 0.30, pull: [500.0, 800.0, 30.0], bend: 1.4e-5, thick: 0.0022, rub: [0.4, 0.6], crease: [400.0, 0.1] };
    /// Swimwear and leggings: hugs, and springs back.
    pub const STRETCH: Self = Self { weight: 0.20, pull: [150.0, 150.0, 45.0], bend: 5.0e-6, thick: 0.0009, rub: [0.7, 0.4], crease: [2000.0, 0.0] };
    pub const NET: Self = Self { weight: 0.05, pull: [60.0, 60.0, 6.0], bend: 1.0e-6, thick: 0.0008, rub: [0.4, 0.4], crease: [2000.0, 0.0] };
    /// Net loaded with silver: as limp as net and heavier than jeans.
    pub const ASSUIT: Self = Self { weight: 0.55, pull: [500.0, 700.0, 12.0], bend: 2.5e-6, thick: 0.0010, rub: [0.3, 0.3], crease: [2000.0, 0.0] };
    pub const LEATHER: Self = Self { weight: 0.75, pull: [3500.0, 3500.0, 700.0], bend: 2.2e-4, thick: 0.0022, rub: [0.4, 0.5], crease: [60.0, 0.35] };
    /// Lined and padded with canvas: a suit jacket.
    pub const SUITING: Self = Self { weight: 0.38, pull: [1800.0, 2200.0, 160.0], bend: 1.3e-4, thick: 0.0024, rub: [0.3, 0.4], crease: [200.0, 0.15] };
}

/// The wearer at the start and the end of a step.
#[derive(Clone, Debug, Default)]
pub struct Body {
    pub from: Vec<Vec3>,
    pub to: Vec<Vec3>,
    pub tris: Vec<[u32; 3]>,
}

/// Flesh gives way: where two parts of the skin face each other with less than `need` metres
/// between them, as the upper arm and the flank, both go back by half of what is missing. Without
/// it the cloth between them has nowhere to be, and one of them comes out through the sleeve.
/// `soft` says for each point whether it may give: not lips, lids and fingers.
pub fn make_room(skin: &mut [Vec3], tris: &[[u32; 3]], need: f32, soft: &[bool]) {
    /// Nothing gives more than this, metres, and parts deeper in each other are left as they are.
    const MOST: f32 = 0.008;
    let out = crate::trim::normals(skin, tris);
    let cell = |p: Vec3| (p / 0.02).floor().as_ivec3();
    let mut cells: HashMap<bevy_math::IVec3, Vec<u32>> = HashMap::new();
    for (i, p) in skin.iter().enumerate().filter(|(i, _)| soft[*i]) {
        cells.entry(cell(*p)).or_default().push(i as u32);
    }
    let reach = need + 2.0 * MOST;
    let mut back: Vec<f32> = skin.iter().zip(&out).zip(soft).map(|((p, n), soft)| {
        if !soft {
            return 0.0;
        }
        let (lo, hi) = (cell(*p - reach), cell(*p + reach));
        let mut gap = f32::MAX;
        for x in lo.x..=hi.x {
            for y in lo.y..=hi.y {
                for z in lo.z..=hi.z {
                    for j in cells.get(&bevy_math::IVec3::new(x, y, z)).into_iter().flatten() {
                        let to = skin[*j as usize] - *p;
                        let far = to.dot(*n);
                        if out[*j as usize].dot(*n) < -0.4 && far > -2.0 * MOST && (to - *n * far).length_squared() < 0.012 * 0.012 {
                            gap = gap.min(far);
                        }
                    }
                }
            }
        }
        (0.5 * (need - gap)).clamp(0.0, MOST)
    }).collect();
    // no step between what gives and what does not
    for _ in 0..3 {
        let mut sum = vec![(0.0f32, 0.0f32); skin.len()];
        for t in tris {
            let all: f32 = t.iter().map(|i| back[*i as usize]).sum();
            t.iter().for_each(|i| { let s = &mut sum[*i as usize]; *s = (s.0 + all / 3.0, s.1 + 1.0); });
        }
        back.iter_mut().zip(sum).zip(soft).filter(|(_, soft)| **soft).for_each(|((b, (s, n)), _)| *b = b.max(s / n.max(1.0)));
    }
    skin.iter_mut().zip(out).zip(back).for_each(|((p, n), b)| *p -= n * b);
}

#[derive(Clone, Copy, Debug)]
pub(crate) struct Weave {
    pub(crate) ids: [u32; 3],
    /// Rows of the inverse of the flat triangle: weights of the edges.
    pub(crate) u: Vec2,
    pub(crate) v: Vec2,
    /// Compliance across, up, bias, over the area.
    pub(crate) soft: [f32; 3],
}

#[derive(Clone, Copy, Debug)]
pub(crate) struct Hinge {
    pub(crate) ids: [u32; 4],
    pub(crate) k: [f32; 4],
    pub(crate) soft: f32,
    /// Both triangles together, m².
    pub(crate) area: f32,
    /// The bend it has taken on for good, as `off` in [`Cloth::bend`].
    pub(crate) set: f32,
    pub(crate) crease: [f32; 2],
}

#[derive(Clone, Copy, Debug)]
struct Touch {
    ids: [u32; 4],
    w: [f32; 4],
    out: Vec3,
    gap: f32,
    thick: f32,
    rub: f32,
}

/// Lightweight fingerprint for reusing the cached body BVH across frames.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
struct BodyKey {
    tris: usize,
    verts: usize,
    sample: [Option<[u32; 3]>; 3],
}

impl BodyKey {
    fn of(body: &Body) -> Self {
        let n = body.tris.len();
        Self {
            tris: n,
            verts: body.from.len(),
            sample: [
                body.tris.first().copied(),
                body.tris.get(n / 2).copied(),
                body.tris.last().copied(),
            ],
        }
    }
}

/// Reusable per-substep buffers so [`Cloth::step`] avoids steady-state heap allocations.
#[derive(Clone, Debug, Default)]
struct Scratch {
    was: Vec<Vec3>,
    near: Vec<Touch>,
    skin: Vec<Option<u32>>,
    push: Vec<f32>,
    found: Vec<(Option<u32>, Vec3, f32)>,
    held_l: Vec<[f32; 3]>,
    stuck: Vec<bool>,
    was_stuck: Vec<bool>,
    all: Vec<Vec3>,
    go: Vec<Vec3>,
    part: Vec<f32>,
    body_tris: Vec<[Vec3; 3]>,
    body_norms: Vec<Vec3>,
}

/// Fast conservative f32 squared distance between two line segments for broadphase rejection.
#[inline]
fn seg_seg_dist_sq_f32(p0: Vec3, p1: Vec3, q0: Vec3, q1: Vec3) -> f32 {
    let (d1, d2, r) = (p1 - p0, q1 - q0, p0 - q0);
    let (a, e, f) = (d1.length_squared(), d2.length_squared(), d2.dot(r));
    if a < 1e-12 || e < 1e-12 {
        return 0.0;
    }
    let (c, b) = (d1.dot(r), d1.dot(d2));
    let den = a * e - b * b;
    // Ill-conditioned / near-parallel edges fall back conservatively to `between_edges` (f64).
    let s = if den > 1e-4 * a * e {
        ((b * f - c * e) / den).clamp(0.0, 1.0)
    } else {
        return 0.0;
    };
    let t_raw = (b * s + f) / e;
    let (s, t) = if t_raw < 0.0 {
        ((-c / a).clamp(0.0, 1.0), 0.0)
    } else if t_raw > 1.0 {
        (((b - c) / a).clamp(0.0, 1.0), 1.0)
    } else {
        (s, t_raw)
    };
    (p0 + d1 * s - (q0 + d2 * t)).length_squared()
}

/// Cloth being worn: one or more garments that also keep out of each other.
#[derive(Clone, Debug, Default)]
pub struct Cloth {
    pub at: Vec<Vec3>,
    pub speed: Vec<Vec3>,
    /// 1/kg; 0 holds a point still.
    pub light: Vec<f32>,
    pub tris: Vec<[u32; 3]>,
    /// Air drag, 1/s.
    pub drag: f32,
    pub gravity: Vec3,
    /// Small steps per second.
    pub rate: f32,
    weave: Vec<Weave>,
    hinges: Vec<Hinge>,
    edges: Vec<[u32; 2]>,
    thick: Vec<f32>,
    rub: Vec<[f32; 2]>,
    /// Bands that hold on to the body: point, triangle, weights, how far off.
    held: Vec<(u32, u32, Vec3, f32)>,
    /// Pairs of points buttoned together, and how far apart they may be.
    buttons: Vec<(u32, u32, f32)>,
    /// Which way the skin faced that each point last lay on.
    side: Vec<Vec3>,
    /// Length of an edge.
    span: f32,
    corners: Tree,
    sides: Tree,
    /// Pairs that may come near before `seen` is out of date.
    faces_near: Vec<[u32; 2]>,
    sides_near: Vec<[u32; 2]>,
    seen: Vec<Vec3>,
    body_tree: Tree,
    body_key: BodyKey,
    scratch: Scratch,
}

/// How far each point looks round, in edges.
const SEE: f32 = 0.33;
/// How far cloth in the skin is pushed out at once, metres. Less, and tight trousers are pulled
/// through the knees and the seat in a squat; without a limit, cloth that starts deep would jump.
const STEPS_OUT: f32 = 0.015;
/// The same for cloth between two parts of the body, as in an armpit: gently, or one throws it at
/// the other.
const SQUEEZED_OUT: f32 = 0.010;
/// Skin that faces cloth from the other side squeezes it when it is this near, metres.
const SQUEEZES: f32 = 0.015;

/// Most threads that cloth is worked out on; 0: one for each core.
static THREADS: AtomicUsize = AtomicUsize::new(0);

/// Lets cloth be worked out on at most `most` threads from now on, 0 for one on each core. A game
/// that hangs clothes while it plays needs its cores for itself.
pub fn use_threads(most: usize) {
    THREADS.store(most, Ordering::Relaxed);
}

fn thread_count() -> usize {
    match THREADS.load(Ordering::Relaxed) {
        0 => std::thread::available_parallelism().map_or(4, usize::from).min(16),
        most => most,
    }
}

/// Runs `f` on parts of `n` items at once and appends their outputs to `out` in index order.
fn split_into<T: Send>(n: usize, out: &mut Vec<T>, f: impl Fn(std::ops::Range<usize>, &mut Vec<T>) + Sync) {
    let threads = thread_count();
    if n < 4096 || threads < 2 {
        f(0..n, out);
        return;
    }
    let part = n.div_ceil(threads);
    let range = |k: usize| (k * part).min(n)..((k + 1) * part).min(n);
    let work = |r: std::ops::Range<usize>| {
        let mut v = Vec::new();
        f(r, &mut v);
        v
    };
    let (work, range) = (&work, &range);
    let first_range = range(0);
    std::thread::scope(|s| {
        // No thread to be had, as in a program that is closing: then this one does that part too.
        let jobs: Vec<_> = (1..threads)
            .map(|k| std::thread::Builder::new().spawn_scoped(s, move || work(range(k))).map_err(|_| k))
            .collect();
        f(first_range, out);
        for j in jobs {
            match j {
                Ok(j) => out.extend(j.join().expect("cloth thread")),
                Err(k) => f(range(k), out),
            }
        }
    });
}

/// Sharp ridges between shallow dents, about -1 to 1, in metres of flat cloth.
fn crumpled(p: Vec2, seed: u32) -> f32 {
    let noise = |p: Vec2, s: u32| {
        let (i, f) = (p.floor(), p - p.floor());
        let at = |x: f32, y: f32| {
            let mut h = ((i.x + x) as i32 as u32).wrapping_mul(0x9e37_79b1) ^ ((i.y + y) as i32 as u32).wrapping_mul(0x85eb_ca77) ^ s.wrapping_mul(0xc2b2_ae3d);
            h = (h ^ (h >> 15)).wrapping_mul(0x2c1b_3c6d);
            h = (h ^ (h >> 12)).wrapping_mul(0x297a_2d39);
            ((h ^ (h >> 15)) >> 8) as f32 / 8_388_608.0 - 1.0
        };
        let u = f * f * (Vec2::splat(3.0) - 2.0 * f);
        let row = |y| at(0.0, y) + (at(1.0, y) - at(0.0, y)) * u.x;
        row(0.0) + (row(1.0) - row(0.0)) * u.y
    };
    let turned = Vec2::from_angle(0.6).rotate(p);
    let bend = Vec2::new(noise(p * 9.0, seed + 5), noise(p * 9.0, seed + 6)) * 0.03;
    (0..2).map(|k| {
        let (wide, part) = [(0.110, 0.75), (0.050, 0.4)][k as usize];
        part * (1.0 - 2.6 * noise((turned + bend) / wide, seed + k).abs())
    }).sum()
}

impl Cloth {
    #[must_use]
    pub fn new() -> Self {
        Self { drag: 1.2, gravity: Vec3::new(0.0, -9.81, 0.0), rate: 1200.0, ..Self::default() }
    }

    /// Adds a garment; gives the number of its first point. Its triangles
    /// follow those already there, in the order of `g`. Hems and seams are
    /// doubled cloth, so they are heavier and stiffer.
    pub fn wear(&mut self, g: &Sewn, f: &Fabric) -> usize {
        let first = self.at.len();
        self.at.extend(&g.at);
        self.speed.resize(self.at.len(), Vec3::ZERO);
        self.thick.resize(self.at.len(), f.thick);
        self.rub.resize(self.at.len(), f.rub);
        // 20 mm of hem, 8 mm of seam.
        let twice = |i: u32| { let e = g.edge[i as usize]; if e[0] < 0.020 || e[2] < 0.008 { 1.0 } else { 0.0f32 } };
        let mut mass = vec![0.0f32; g.at.len()];
        let mut sides: HashMap<[u32; 2], Vec<(u32, f32, f32, f32)>> = HashMap::new();
        let mut spans = (0.0f64, 0u32);
        for (n, (t, q)) in g.tris.iter().zip(&g.flat).enumerate() {
            // elastic was sewn on stretched: at rest the cloth is shorter there
            let short = |p: Vec2| g.snug.get(n).map_or(p, |(way, k)| p - *way * (p.dot(*way) * (1.0 - k)));
            let q = &g.rest.get(n).unwrap_or(q).map(short);
            let (e1, e2) = (q[1] - q[0], q[2] - q[0]);
            let det = e1.perp_dot(e2);
            let area = det.abs() * 0.5;
            let double = 1.0 + t.iter().map(|i| twice(*i)).sum::<f32>() / 3.0;
            for i in t {
                mass[*i as usize] += f.weight * area * double / 3.0;
            }
            let ids = t.map(|i| i + first as u32);
            // [Fu Fv] = [x1-x0 x2-x0] * inverse([e1 e2])
            self.weave.push(Weave { ids, u: Vec2::new(e2.y, -e1.y) / det, v: Vec2::new(-e2.x, e1.x) / det, soft: f.pull.map(|k| 1.0 / (k * double * area)) });
            self.tris.push(ids);
            for k in 0..3 {
                let (a, b, c) = (k, (k + 1) % 3, (k + 2) % 3);
                // cotangents at both ends of side a-b
                let cot = |o: usize, p: usize, r: usize| { let (x, y) = (q[p] - q[o], q[r] - q[o]); x.dot(y) / x.perp_dot(y).abs().max(1e-12) };
                let (ia, ib) = (ids[a], ids[b]);
                let (ca, cb) = (cot(a, b, c), cot(b, a, c));
                let (key, ca, cb) = if ia < ib { ([ia, ib], ca, cb) } else { ([ib, ia], cb, ca) };
                sides.entry(key).or_default().push((ids[c], ca, cb, area));
                spans = (spans.0 + f64::from(q[a].distance(q[b])), spans.1 + 1);
            }
        }
        self.span = self.span.max((spans.0 / f64::from(spans.1.max(1))) as f32);
        self.light.extend(mass.iter().map(|m| 1.0 / m.max(1e-9)));
        let mut sides: Vec<_> = sides.into_iter().collect();
        sides.sort_by_key(|s| s.0);
        for (e, two) in sides {
            self.edges.push(e);
            if let [(c, ca, cb, x), (d, da, db, y)] = two[..] {
                // Bergou et al. 2006: bending of a flat sheet is a fixed square form.
                let k = [cb + db, ca + da, -(ca + cb), -(da + db)];
                let double = 1.0 + 3.0 * (twice(e[0] - first as u32) + twice(e[1] - first as u32));
                self.hinges.push(Hinge { ids: [e[0], e[1], c, d], k, soft: (x + y) / (3.0 * f.bend * double), area: x + y, set: 0.0, crease: f.crease });
            }
        }
        self.corners = Tree::default();
        self.seen.clear();
        first
    }

    /// Makes points hold on to the body where they are, as an elastic band
    /// does: up and down and round, but not off it.
    pub fn hold(&mut self, points: impl Iterator<Item = u32>, body: &Body) {
        let tree = Tree::new(body.tris.len(), |t| bounds(&body.tris[t as usize].map(|i| body.from[i as usize]), 0.0));
        for i in points {
            let p = self.at[i as usize];
            let far = |t: u32| { let q = body.tris[t as usize].map(|i| body.from[i as usize]); on_triangle(p, q[0], q[1], q[2]).1.length() };
            if let Some(t) = tree.nearest(p, 0.2, far) {
                let q = body.tris[t as usize].map(|i| body.from[i as usize]);
                self.held.push((i, t, on_triangle(p, q[0], q[1], q[2]).0, 0.0025));
            }
        }
    }

    /// As [`Self::hold`], but only on to the triangles of the body that `on` says,
    /// and each point stays as far off as it hangs now: a trouser leg that is
    /// hooked to the boot in it.
    pub fn hook(&mut self, points: impl Iterator<Item = u32>, body: &Body, on: impl Fn(Vec3) -> bool) {
        let tris: Vec<u32> = (0..body.tris.len() as u32).filter(|t| on(body.tris[*t as usize].iter().map(|i| body.from[*i as usize]).sum::<Vec3>() / 3.0)).collect();
        let corners = |k: u32| body.tris[tris[k as usize] as usize].map(|i| body.from[i as usize]);
        let tree = Tree::new(tris.len(), |k| bounds(&corners(k), 0.0));
        for i in points {
            let p = self.at[i as usize];
            let far = |k: u32| { let q = corners(k); on_triangle(p, q[0], q[1], q[2]).1.length() };
            if let Some(k) = tree.nearest(p, 0.2, far) {
                let q = corners(k);
                let w = on_triangle(p, q[0], q[1], q[2]).0;
                let out = (q[1] - q[0]).cross(q[2] - q[0]).normalize_or(Vec3::Y);
                self.held.push((i, tris[k as usize], w, (p - blend(q, w)).dot(out).max(0.0025)));
            }
        }
    }

    /// The same for cloth that is strapped or snapped on over other clothes: it stays as far off the body as it is.
    pub fn strap(&mut self, points: impl Iterator<Item = u32>, body: &Body) {
        let from = self.held.len();
        self.hold(points, body);
        for (i, t, w, off) in &mut self.held[from..] {
            let q = body.tris[*t as usize].map(|i| body.from[i as usize]);
            let out = (q[1] - q[0]).cross(q[2] - q[0]).normalize_or(Vec3::Y);
            *off = (self.at[*i as usize] - blend(q, *w)).dot(out).clamp(0.0025, 0.05);
        }
    }

    /// What holds on to the body among `points` comes `by` nearer to it, until it is `least` off. A
    /// waistband that closes over a shirt presses it down like that; at once, it would go through it.
    pub fn tighten(&mut self, points: std::ops::Range<u32>, by: f32, least: f32) {
        for (_, _, _, off) in self.held.iter_mut().filter(|h| points.contains(&h.0) && h.3 > least) {
            *off = (*off - by).max(least);
        }
    }

    /// Draws triangles `which` in, across and along their warp, to the share `k` says at a
    /// place, as a hand gathers a shirt before it is tucked in. Give what this returns to
    /// [`Self::undo`] to let it out again.
    pub fn gather(&mut self, which: std::ops::Range<usize>, k: impl Fn(Vec3) -> Vec2) -> Vec<(usize, [Vec2; 2])> {
        let mut old = Vec::new();
        for t in which {
            let p = self.weave[t].ids.map(|i| self.at[i as usize]);
            let k = k((p[0] + p[1] + p[2]) / 3.0);
            if k.min_element() < 0.999 {
                let w = &mut self.weave[t];
                old.push((t, [w.u, w.v]));
                w.u /= k.x;
                w.v /= k.y;
            }
        }
        old
    }

    pub fn undo(&mut self, gathered: &[(usize, [Vec2; 2])]) {
        gathered.iter().for_each(|(t, [u, v])| (self.weave[*t].u, self.weave[*t].v) = (*u, *v));
    }

    /// Buttons two points together: they come no further apart than `far`.
    pub fn button(&mut self, i: u32, j: u32, far: f32) {
        self.buttons.push((i, j, far));
    }

    /// What is held to the body and yet hangs far off it is caught behind other cloth, for instance
    /// after a deep bend, and would stay so for good. It may go through to where it belongs, and
    /// the cloth next to it too.
    fn free_what_is_stuck(&self, scratch: &mut Scratch, place: impl Fn(u32) -> Vec3, tris: &[[u32; 3]]) {
        if self.held.is_empty() {
            return;
        }
        const FAR: f32 = 0.020;
        scratch.stuck.clear();
        scratch.stuck.resize(self.at.len(), false);
        let mut any = false;
        for (i, t, w, off) in &self.held {
            let q = tris[*t as usize].map(&place);
            let out = (q[1] - q[0]).cross(q[2] - q[0]).normalize_or(Vec3::Y);
            if self.at[*i as usize].distance(blend(q, *w) + out * *off) > FAR {
                scratch.stuck[*i as usize] = true;
                any = true;
            }
        }
        if !any {
            return;
        }
        for _ in 0..2 {
            scratch.was_stuck.clear();
            scratch.was_stuck.extend_from_slice(&scratch.stuck);
            for t in self.tris.iter().filter(|t| t.iter().any(|i| scratch.was_stuck[*i as usize])) {
                t.iter().for_each(|i| scratch.stuck[*i as usize] = true);
            }
        }
        scratch.near.retain(|t| !t.ids.iter().any(|i| scratch.stuck[*i as usize]));
    }

    pub fn let_go(&mut self) {
        self.buttons.clear();
        self.held.clear();
    }

    /// Moves on by `dt` seconds while the body goes from `from` to `to`.
    pub fn step(&mut self, body: &Body, dt: f32) {
        let n = self.at.len();
        let steps = (dt * self.rate).ceil().max(1.0) as usize;
        // No point may go further at once than it looks about itself, by the way the wearer goes: a
        // boot that is pulled out of the snow is faster than that.
        let mean = |p: &[Vec3]| p.iter().sum::<Vec3>() / p.len().max(1) as f32;
        let goes = mean(&body.to) - mean(&body.from);
        let most = body.from.iter().zip(&body.to).map(|(a, b)| (*b - *a - goes).length_squared()).fold(0.0, f32::max).sqrt();
        let steps = steps.max((most / (0.25 * SEE * self.span).max(1e-5)).ceil().min(3.0 * steps as f32) as usize);
        let h = dt / steps as f32;
        let mut body_tree = std::mem::take(&mut self.body_tree);
        let has_body = !body.tris.is_empty();
        if has_body {
            let swept = |t: u32| {
                let [a, b, c] = body.tris[t as usize];
                let (a0, b0, c0) = (body.from[a as usize], body.from[b as usize], body.from[c as usize]);
                let (a1, b1, c1) = (body.to[a as usize], body.to[b as usize], body.to[c as usize]);
                (
                    a0.min(b0).min(c0).min(a1.min(b1).min(c1)),
                    a0.max(b0).max(c0).max(a1.max(b1).max(c1)),
                )
            };
            let key = BodyKey::of(body);
            if body_tree.item_count() == body.tris.len() && self.body_key == key {
                body_tree.refit(swept);
            } else {
                body_tree = Tree::new(body.tris.len(), swept);
                self.body_key = key;
            }
        }
        let place = |i: u32, s: f32| body.from[i as usize].lerp(body.to[i as usize], s);
        let whole = Whole::new(body, steps);
        let mut scratch = std::mem::take(&mut self.scratch);
        self.side.resize(n, Vec3::ZERO);
        scratch.skin.clear();
        scratch.skin.resize(n, None);
        scratch.push.clear();
        scratch.push.resize(n, STEPS_OUT);
        for k in 0..steps {
            let (s0, s1) = (k as f32 / steps as f32, (k + 1) as f32 / steps as f32);
            scratch.was.clear();
            scratch.was.extend_from_slice(&self.at);
            self.look(&mut scratch.near);
            self.free_what_is_stuck(&mut scratch, |i| place(i, s0), &body.tris);
            let slow = (-self.drag * h).exp();
            for i in 0..n {
                if self.light[i] > 0.0 {
                    self.speed[i] = (self.speed[i] + self.gravity * h) * slow;
                    self.at[i] += self.speed[i] * h;
                }
            }
            self.weave(h, &mut scratch.held_l);
            // Which part of the skin is under each point; asked now and then.
            // Cloth pressed into a limb must not come out on the far side, so
            // skin that faces the other way does not count.
            if k % 6 == 0 {
                if has_body {
                    let (at, side) = (&self.at, &self.side);
                    scratch.body_tris.clear();
                    scratch.body_norms.clear();
                    scratch.body_tris.reserve(body.tris.len());
                    scratch.body_norms.reserve(body.tris.len());
                    for &[a, b, c] in &body.tris {
                        let q = [place(a, s1), place(b, s1), place(c, s1)];
                        scratch.body_norms.push((q[1] - q[0]).cross(q[2] - q[0]));
                        scratch.body_tris.push(q);
                    }
                    let (b_tris, b_norms) = (&scratch.body_tris, &scratch.body_norms);
                    scratch.found.clear();
                    split_into(n, &mut scratch.found, |r, out| {
                        for i in r {
                            let p = at[i];
                            let s_i = side[i];
                            let t = body_tree.nearest_sq(p, 0.05 * 0.05, |t| {
                                let ti = t as usize;
                                if b_norms[ti].dot(s_i) < 0.0 {
                                    f32::INFINITY
                                } else {
                                    let q = b_tris[ti];
                                    on_triangle(p, q[0], q[1], q[2]).1.length_squared()
                                }
                            });
                            let lies = t.map_or(Vec3::ZERO, |t| {
                                let ti = t as usize;
                                let face = b_norms[ti].normalize_or_zero();
                                // only what touches the skin has a side
                                if (p - b_tris[ti][0]).dot(face) < 0.012 { face } else { Vec3::ZERO }
                            });
                            let squeezed = lies != Vec3::ZERO
                                && body_tree
                                    .nearest_sq(p, SQUEEZES * SQUEEZES, |t| {
                                        let ti = t as usize;
                                        if b_norms[ti].normalize_or_zero().dot(lies) > -0.3 {
                                            f32::INFINITY
                                        } else {
                                            let q = b_tris[ti];
                                            on_triangle(p, q[0], q[1], q[2]).1.length_squared()
                                        }
                                    })
                                    .is_some();
                            out.push((t, lies, if squeezed { SQUEEZED_OUT } else { STEPS_OUT }));
                        }
                    });
                    scratch.skin.clear();
                    scratch.push.clear();
                    self.side.clear();
                    for &(t, lies, p) in &scratch.found {
                        scratch.skin.push(t);
                        scratch.push.push(p);
                        self.side.push(lies);
                    }
                } else {
                    scratch.skin.fill(None);
                    scratch.push.fill(STEPS_OUT);
                    self.side.fill(Vec3::ZERO);
                }
            }
            for (i, t) in scratch.skin.iter().enumerate() {
                let Some(t) = t else { continue };
                if self.light[i] <= 0.0 {
                    continue;
                }
                let ids = body.tris[*t as usize];
                let q = ids.map(|i| place(i, s1));
                let (w, off) = on_triangle(self.at[i], q[0], q[1], q[2]);
                let here = blend(q, w);
                let face = (q[1] - q[0]).cross(q[2] - q[0]).normalize_or(Vec3::Y);
                let deep = self.thick[i] + 0.0015 - if off.dot(face) > 0.0 { off.length() } else { off.dot(face) };
                if deep > 0.0 {
                    let out = if off.dot(face) > 1e-4 { off.normalize() } else { face };
                    self.at[i] += out * deep.min(scratch.push[i]);
                    let slid = (self.at[i] - scratch.was[i]) - (here - blend(ids.map(|i| place(i, s0)), w));
                    let slid = slid - out * slid.dot(out);
                    self.at[i] -= slid * (self.rub[i][0] * deep / slid.length().max(1e-12)).min(1.0);
                }
            }
            for (i, t, w, off) in &self.held {
                let q = body.tris[*t as usize].map(|i| place(i, s1));
                let out = (q[1] - q[0]).cross(q[2] - q[0]).normalize_or(Vec3::Y);
                let p = &mut self.at[*i as usize];
                *p += (blend(q, *w) + out * *off - *p) * 0.25;
            }
            for (i, j, far) in &self.buttons {
                let (i, j) = (*i as usize, *j as usize);
                let d = self.at[j] - self.at[i];
                let more = d.length() - far;
                if more > 0.0 {
                    let pull = d.normalize_or_zero() * (more * 0.2);
                    self.at[i] += pull;
                    self.at[j] -= pull;
                }
            }
            self.keep_apart(&scratch.near, &scratch.was);
            self.stop_short(&mut scratch, &whole, s0);
            for i in 0..n {
                self.speed[i] = (self.at[i] - scratch.was[i]) / h;
            }
        }
        self.body_tree = body_tree;
        self.scratch = scratch;
    }

    /// Shortens each point's way so that nothing meets. Between two close parts
    /// stands a gap with two flat sides; neither part may use up more than
    /// 45 hundredths of it. Away from each other and past each other is free, and
    /// so is the way the wearer goes and turns as a whole.
    fn stop_short(&mut self, scratch: &mut Scratch, whole: &Whole, s: f32) {
        let n = self.at.len();
        let far = 0.45 * SEE * self.span;
        scratch.all.clear();
        scratch.all.extend(scratch.was.iter().map(|p| whole.way(*p, s)));
        scratch.go.clear();
        scratch.go.extend(
            self.at
                .iter()
                .zip(&scratch.was)
                .zip(&scratch.all)
                .map(|((a, b), all)| (*a - *b - *all).clamp_length_max(far)),
        );
        // First only what goes into a gap is taken off, so that folds that lie on each other can
        // still slide: a boot that is pulled up takes all the folds round it along.
        for _ in 0..6 {
            let mut less = false;
            for t in &scratch.near {
                let may = 0.40 * (t.gap - 1e-5).max(0.0);
                for (i, w) in t.ids.iter().zip(t.w) {
                    let way = if w.is_sign_negative() { t.out } else { -t.out };
                    let over = scratch.go[*i as usize].dot(way) - may;
                    if over > 1e-7 {
                        scratch.go[*i as usize] -= way * over;
                        less = true;
                    }
                }
            }
            if !less {
                break;
            }
        }
        // Where that takes them into another gap, they stop.
        scratch.part.clear();
        scratch.part.resize(n, 1.0);
        for t in &scratch.near {
            // a little for rounding, but never as much as what is left of the gap
            let may = 0.45 * (t.gap - 1e-5).max(0.0) + (0.1 * t.gap).min(2e-6);
            for (i, w) in t.ids.iter().zip(t.w) {
                // sides are told apart by the sign of the weight, -0 included
                let toward = if w.is_sign_negative() { scratch.go[*i as usize].dot(t.out) } else { -scratch.go[*i as usize].dot(t.out) };
                if toward > may {
                    scratch.part[*i as usize] = scratch.part[*i as usize].min(may / toward);
                }
            }
        }
        for i in 0..n {
            self.at[i] = scratch.was[i] + scratch.all[i] + scratch.go[i] * scratch.part[i];
        }
    }

    /// Threads: along the weft, along the warp, and the angle between them.
    /// Once through all triangles and once back: a single sweep one way passes
    /// errors along like a wave, which feeds on itself and shakes the cloth
    /// apart, while there and back again is a symmetric step that only calms.
    fn weave(&mut self, h: f32, held: &mut Vec<[f32; 3]>) {
        let per = 1.0 / (h * h);
        let one = |w: &Weave, held: &mut [f32; 3], at: &mut [Vec3], light: &[f32]| {
            let [a, b, c] = w.ids.map(|i| i as usize);
            let (la, lb, lc) = (light[a], light[b], light[c]);
            let mut pull = |at: &mut [Vec3], k: usize, g1: Vec3, g2: Vec3, off: f32, soft: f32| {
                let g0 = -(g1 + g2);
                let sum = la * g0.length_squared() + lb * g1.length_squared() + lc * g2.length_squared() + soft * per;
                let l = -(off + soft * per * held[k]) / sum.max(1e-20);
                held[k] += l;
                at[a] += g0 * (l * la);
                at[b] += g1 * (l * lb);
                at[c] += g2 * (l * lc);
            };
            for (k, r) in [w.u, w.v].into_iter().enumerate() {
                let f = (at[b] - at[a]) * r.x + (at[c] - at[a]) * r.y;
                let l = f.length();
                // Cloth gives way when squeezed: threads buckle finer than the mesh.
                let soft = if l < 1.0 { w.soft[k] * 3.0 } else { w.soft[k] };
                let d = f / l.max(1e-9);
                pull(at, k, d * r.x, d * r.y, l - 1.0, soft);
            }
            let (e1, e2) = (at[b] - at[a], at[c] - at[a]);
            let (fu, fv) = (e1 * w.u.x + e2 * w.u.y, e1 * w.v.x + e2 * w.v.y);
            pull(at, 2, fv * w.u.x + fu * w.v.x, fv * w.u.y + fu * w.v.y, fu.dot(fv), w.soft[2]);
        };
        held.clear();
        held.resize(self.weave.len(), [0.0f32; 3]);
        self.weave.iter().zip(held.iter_mut()).for_each(|(w, l)| one(w, l, &mut self.at, &self.light));
        self.bend(h);
        self.weave.iter().zip(held.iter_mut()).rev().for_each(|(w, l)| one(w, l, &mut self.at, &self.light));
    }

    fn bend(&mut self, h: f32) {
        let per = 1.0 / (h * h);
        for g in &mut self.hinges {
            let ids = g.ids.map(|i| i as usize);
            let [a, b, c, d] = ids.map(|i| self.at[i]);
            // How far the sheet is bent along its normal: angle times length of the fold.
            let off = a * g.k[0] + b * g.k[1] + c * g.k[2] + d * g.k[3];
            let up = ((b - a).cross(c - a) + (d - a).cross(b - a)).normalize_or_zero();
            let bent = off.dot(up);
            let most = g.crease[0] * g.area / 3.0;
            if (bent - g.set).abs() > most {
                let go = (bent - g.set) - most.copysign(bent - g.set);
                let (set, share) = (g.set + go * (h * 6.0), g.crease[1] * bent.abs());
                // It takes on a share of a bend; pulled flat, it keeps what the
                // threads do not give up.
                g.set = if set.abs() > g.set.abs() { set.clamp(-share.max(g.set.abs()), share.max(g.set.abs())) } else { set };
            }
            let off = off - up * g.set;
            let sum = (0..4).map(|k| g.k[k] * g.k[k] * self.light[ids[k]]).sum::<f32>() + g.soft * per;
            for k in 0..4 {
                self.at[ids[k]] -= off * (g.k[k] * self.light[ids[k]] / sum);
            }
        }
    }

    /// Creases a garment that is being worn from point `first` on as washing
    /// and wear do: ridges and dents a few centimetres long, `high` metres.
    pub fn crumple(&mut self, g: &Sewn, first: usize, high: f32, seed: u32) {
        // corner across a side of a triangle, and that side, on the flat piece
        let mut sides: HashMap<[u32; 3], [Vec2; 3]> = HashMap::new();
        for ((t, q), back) in g.tris.iter().zip(&g.flat).zip(&g.back) {
            let q = if *back { q.map(|p| p + Vec2::new(7.3, 2.1)) } else { *q };
            for k in 0..3 {
                let (a, b, c) = (k, (k + 1) % 3, (k + 2) % 3);
                let (a, b) = if t[a] < t[b] { (a, b) } else { (b, a) };
                sides.insert([t[a], t[b], t[c]], [q[a], q[b], q[c]]);
            }
        }
        let lift = |p: Vec2| p.extend(high * crumpled(p, seed));
        for h in &mut self.hinges {
            let Some([a, b, c, d]) = h.ids.map(|i| i.checked_sub(first as u32)).into_iter().collect::<Option<Vec<_>>>().and_then(|v| <[u32; 4]>::try_from(v).ok()) else { continue };
            let (a, b) = (a.min(b), a.max(b));
            // Not across a seam, where the two pieces lie elsewhere.
            if let (Some(x), Some(y)) = (sides.get(&[a, b, c]), sides.get(&[a, b, d]))
                && x[0].distance(y[0]) + x[1].distance(y[1]) < 1e-5
            {
                let [a, b, c, d] = [x[0], x[1], x[2], y[2]].map(lift);
                let off = a * h.k[0] + b * h.k[1] + c * h.k[2] + d * h.k[3];
                h.set = off.dot(((b - a).cross(c - a) + (d - a).cross(b - a)).normalize_or_zero());
            }
        }
    }

    /// Presses the skin in where it would show through the clothes, as they do
    /// themselves: at least `under` metres below the cloth. For drawing; `out`
    /// is which way each point of the skin faces.
    pub fn tuck(&self, skin: &mut [Vec3], out: &[Vec3], under: f32) {
        let corners = |t: u32| self.tris[t as usize].map(|i| self.at[i as usize]);
        let tree = Tree::new(self.tris.len(), |t| bounds(&corners(t), 0.0));
        for (p, n) in skin.iter_mut().zip(out) {
            // off: from the cloth to the skin
            let off = |t: u32| { let q = corners(t); on_triangle(*p, q[0], q[1], q[2]).1 };
            if let Some(t) = tree.nearest(*p, 0.015, |t| off(t).length()) {
                let off = off(t);
                let high = off.dot(*n) + under;
                if high > 0.0 && (off - *n * off.dot(*n)).length() < 0.004 {
                    *p -= *n * high.min(0.010);
                }
            }
        }
    }

    /// Takes over the creases of `old`, whose triangles were each cut in four
    /// ([`Sewn::finer`]) to make this cloth: half a fold on each half edge.
    /// `halves`: old edge to first point of its garment now, first point then,
    /// and the new point in its middle.
    pub fn creased_as(&mut self, old: &Self, halves: &HashMap<[u32; 2], (u32, u32, u32)>) {
        let mut sets = HashMap::new();
        for g in &old.hinges {
            let [a, b] = [g.ids[0], g.ids[1]];
            if let Some((now, then, m)) = halves.get(&[a.min(b), a.max(b)]) {
                sets.insert([a - then + now, *m], g.set * 0.5);
                sets.insert([b - then + now, *m], g.set * 0.5);
            }
        }
        for g in &mut self.hinges {
            let [a, b] = [g.ids[0], g.ids[1]];
            if let Some(s) = sets.get(&[a.min(b), a.max(b)]) {
                g.set = *s;
            }
        }
    }

    /// Finds all that is close.
    fn look(&mut self, near: &mut Vec<Touch>) {
        let n = self.at.len();
        let see = SEE * self.span;
        let slack = 0.35 * self.span;
        let all = if self.seen.len() == n { self.at.iter().zip(&self.seen).map(|(a, b)| *a - *b).sum::<Vec3>() / n as f32 } else { Vec3::ZERO };
        let need_rebuild = if self.seen.len() != n {
            true
        } else {
            let (mut d1, mut d2) = (0.0f32, 0.0f32);
            for (a, b) in self.at.iter().zip(&self.seen) {
                let d_sq = (*a - *b - all).length_squared();
                if d_sq > d1 {
                    d2 = d1;
                    d1 = d_sq;
                } else if d_sq > d2 {
                    d2 = d_sq;
                }
            }
            // Exact triangle-inequality trigger: no disjoint pair can close by more than `sqrt(d1) + sqrt(d2)`.
            d1.sqrt() + d2.sqrt() > slack
        };
        if need_rebuild {
            let at = &self.at;
            let tri = |t: u32| bounds(&self.tris[t as usize].map(|i| at[i as usize]), 0.0);
            let side = |e: u32| bounds(&self.edges[e as usize].map(|i| at[i as usize]), 0.0);
            // A tree keeps its shape, for cloth keeps its neighbours.
            let (mut corners, mut sides) = (std::mem::take(&mut self.corners), std::mem::take(&mut self.sides));
            if self.seen.len() == n {
                corners.refit(tri);
                sides.refit(side);
            } else {
                corners = Tree::new(self.tris.len(), tri);
                sides = Tree::new(self.edges.len(), side);
            }
            let reach = see + slack;
            let reach_sq = reach * reach;
            let reach_pad = reach + 2e-5;
            let reach_pad_sq = reach_pad * reach_pad;
            let mut faces_near = std::mem::take(&mut self.faces_near);
            faces_near.clear();
            split_into(n, &mut faces_near, |r, out| {
                for i in r {
                    let p = at[i];
                    corners.touching(p - reach, p + reach, |t| {
                        let ids = self.tris[t as usize];
                        if !ids.contains(&(i as u32)) {
                            let (lo, hi) = corners.item_bounds(t);
                            if box_point_dist_sq(lo, hi, p) < reach_sq {
                                out.push([i as u32, t]);
                            }
                        }
                    });
                }
            });
            let mut sides_near = std::mem::take(&mut self.sides_near);
            sides_near.clear();
            split_into(self.edges.len(), &mut sides_near, |r, out| {
                for e in r {
                    let (lo, hi) = sides.item_bounds(e as u32);
                    let [a, b] = self.edges[e];
                    let (p, q) = (at[a as usize], at[b as usize]);
                    sides.touching(lo - reach, hi + reach, |f| {
                        if f as usize > e {
                            let [c, d] = self.edges[f as usize];
                            if a != c && a != d && b != c && b != d {
                                let (flo, fhi) = sides.item_bounds(f);
                                if box_box_dist_sq(lo, hi, flo, fhi) >= reach_sq {
                                    return;
                                }
                                let (r, s) = (at[c as usize], at[d as usize]);
                                if seg_seg_dist_sq_f32(p, q, r, s) > reach_pad_sq {
                                    return;
                                }
                                if between_edges(p, q, r, s).2.length_squared() < reach_sq {
                                    out.push([e as u32, f]);
                                }
                            }
                        }
                    });
                }
            });
            (self.faces_near, self.sides_near) = (faces_near, sides_near);
            (self.corners, self.sides) = (corners, sides);
            self.seen.clear();
            self.seen.extend_from_slice(&self.at);
        }
        let at = &self.at;
        let touch = |ids: [u32; 4], w: [f32; 4], d: Vec3| {
            let gap = d.length();
            let (a, b) = (ids[0] as usize, ids[3] as usize);
            Touch { ids, w, out: d / gap.max(1e-12), gap, thick: (self.thick[a] + self.thick[b]) * 0.5, rub: self.rub[a][1].min(self.rub[b][1]) }
        };
        let see_sq = see * see;
        // Conservative pad guarantees the f32 AABB reject never drops a DVec3 contact <= see.
        let see_pad = see + 1e-5;
        let see_pad_sq = see_pad * see_pad;
        near.clear();
        split_into(self.faces_near.len(), near, |r, out| {
            for [i, t] in &self.faces_near[r] {
                let ids = self.tris[*t as usize];
                let p = at[*i as usize];
                let q = ids.map(|i| at[i as usize]);
                let lo = q[0].min(q[1]).min(q[2]);
                let hi = q[0].max(q[1]).max(q[2]);
                if box_point_dist_sq(lo, hi, p) > see_pad_sq {
                    continue;
                }
                let (w, d) = on_triangle(p, q[0], q[1], q[2]);
                if d.length_squared() < see_sq {
                    out.push(touch([*i, ids[0], ids[1], ids[2]], [1.0, -w.x.max(0.0), -w.y.max(0.0), -w.z.max(0.0)], d));
                }
            }
        });
        split_into(self.sides_near.len(), near, |r, out| {
            for [e, f] in &self.sides_near[r] {
                let ([a, b], [c, d]) = (self.edges[*e as usize], self.edges[*f as usize]);
                let [p, q, r, s] = [a, b, c, d].map(|i| at[i as usize]);
                if box_box_dist_sq(p.min(q), p.max(q), r.min(s), r.max(s)) > see_pad_sq {
                    continue;
                }
                let (x, y, v) = between_edges(p, q, r, s);
                if v.length_squared() < see_sq {
                    out.push(touch([a, b, c, d], [(1.0 - x).abs(), x.abs(), -(1.0 - y), -y], v));
                }
            }
        });
    }

    fn keep_apart(&mut self, touches: &[Touch], was: &[Vec3]) {
        // Near enough to touch before the step is over.
        for t in touches.iter().filter(|t| t.gap < t.thick * 2.0 + 0.001) {
            let ids = t.ids.map(|i| i as usize);
            let sum: f32 = (0..4).map(|k| t.w[k] * t.w[k] * self.light[ids[k]]).sum();
            if sum <= 0.0 {
                continue;
            }
            let apart = (0..4).map(|k| self.at[ids[k]] * t.w[k]).sum::<Vec3>();
            let deep = t.thick - apart.dot(t.out);
            if deep <= 0.0 {
                continue;
            }
            // Not all at once, or cloth that starts too close would jump.
            let deep = deep.min(0.25 * t.thick);
            let slid = apart - (0..4).map(|k| was[ids[k]] * t.w[k]).sum::<Vec3>();
            let slid = slid - t.out * slid.dot(t.out);
            let push = t.out * deep - slid * (t.rub * deep / slid.length().max(1e-12)).min(1.0);
            for k in 0..4 {
                self.at[ids[k]] += push * (t.w[k] * self.light[ids[k]] / sum);
            }
        }
    }

    pub(crate) fn weave_elements(&self) -> &[Weave] {
        &self.weave
    }

    pub(crate) fn hinge_elements(&self) -> &[Hinge] {
        &self.hinges
    }

    pub(crate) fn hinge_elements_mut(&mut self) -> &mut [Hinge] {
        &mut self.hinges
    }

    pub(crate) fn edge_list(&self) -> &[[u32; 2]] {
        &self.edges
    }

    #[allow(dead_code)]
    pub(crate) fn thicknesses(&self) -> &[f32] {
        &self.thick
    }

    #[allow(dead_code)]
    pub(crate) fn friction_pairs(&self) -> &[[f32; 2]] {
        &self.rub
    }

    #[allow(dead_code)]
    pub(crate) fn held_points(&self) -> &[(u32, u32, Vec3, f32)] {
        &self.held
    }

    #[allow(dead_code)]
    pub(crate) fn button_pairs(&self) -> &[(u32, u32, f32)] {
        &self.buttons
    }

    /// How many edges go through a triangle of the cloth: 0, always.
    #[must_use]
    pub fn crossings(&self) -> usize {
        let tree = Tree::new(self.tris.len(), |t| bounds(&self.tris[t as usize].map(|i| self.at[i as usize]), 0.0));
        let mut hits = Vec::new();
        split_into(self.edges.len(), &mut hits, |r, out| {
            for e in &self.edges[r] {
                let [p, q] = e.map(|i| self.at[i as usize]);
                tree.touching(p.min(q), p.max(q), |t| {
                    let ids = self.tris[t as usize];
                    let [a, b, c] = ids.map(|i| self.at[i as usize]);
                    if !ids.contains(&e[0]) && !ids.contains(&e[1]) && pierces(p, q, a, b, c) {
                        out.push(());
                    }
                });
            }
        });
        hits.len()
    }

    /// Mean and largest stretch of the threads, as a share of their length.
    #[must_use]
    pub fn stretch(&self) -> [f32; 2] {
        let (mut sum, mut most) = (0.0, 0.0f32);
        for w in &self.weave {
            let [a, b, c] = w.ids.map(|i| self.at[i as usize]);
            for r in [w.u, w.v] {
                let s = (((b - a) * r.x + (c - a) * r.y).length() - 1.0).max(0.0);
                sum += s;
                most = most.max(s);
            }
        }
        [sum / (2 * self.weave.len()).max(1) as f32, most]
    }

    #[must_use]
    pub fn normals(&self) -> Vec<Vec3> {
        let mut n = vec![Vec3::ZERO; self.at.len()];
        for t in &self.tris {
            let [a, b, c] = t.map(|i| self.at[i as usize]);
            for i in t {
                n[*i as usize] += (b - a).cross(c - a);
            }
        }
        n.iter().map(|n| n.normalize_or(Vec3::Y)).collect()
    }
}

/// How a wearer goes as a whole in one small step: along, and round the
/// upright; round every axis when somebody goes head over heels. Without the turn, layers that touch in the crook of an arm would
/// be left behind by somebody who spins, and the sleeve would come off.
pub(crate) struct Whole {
    middle: [Vec3; 2],
    along: Vec3,
    /// Sine and cosine less one of the turn.
    turn: [f32; 2],
    /// Head over heels: this instead.
    over: Option<Quat>,
}

/// The turn that takes `from` to `to` best, each seen from its middle, for turns of less than half a radian.
fn turned(body: &Body, middle: [Vec3; 2]) -> Vec3 {
    let mut whole = Quat::IDENTITY;
    for _ in 0..3 {
        let (mut m, mut l) = (Mat3::ZERO, Vec3::ZERO);
        for (a, b) in body.from.iter().zip(&body.to) {
            let (a, b) = (whole * (*a - middle[0]), *b - middle[1]);
            l += a.cross(b);
            m += Mat3::from_diagonal(Vec3::splat(a.length_squared())) - Mat3::from_cols(a * a.x, a * a.y, a * a.z);
        }
        if m.determinant().abs() < 1e-9 {
            break;
        }
        whole = (Quat::from_scaled_axis(m.inverse() * l) * whole).normalize();
    }
    whole.to_scaled_axis()
}

impl Whole {
    pub(crate) fn new(body: &Body, steps: usize) -> Self {
        let mean = |p: &[Vec3]| p.iter().sum::<Vec3>() / p.len().max(1) as f32;
        let middle = [mean(&body.from), mean(&body.to)];
        let (mut across, mut same) = (0.0, 0.0);
        for (a, b) in body.from.iter().zip(&body.to) {
            let (a, b) = (*a - middle[0], *b - middle[1]);
            across += a.z * b.x - a.x * b.z;
            same += a.x * b.x + a.z * b.z;
        }
        let turn = if same > 0.0 || across != 0.0 { across.atan2(same) } else { 0.0 } / steps as f32;
        // Whoever bends keeps their clothes hanging; past two radians a second (of 60 pictures) they go along.
        let all = turned(body, middle);
        let tips = all.with_y(0.0).length();
        let over = (tips > 0.033).then(|| Quat::from_scaled_axis((all.with_y(0.0) * ((tips - 0.033) / 0.033).min(1.0) + Vec3::Y * all.y) / steps as f32));
        Self { middle, along: (middle[1] - middle[0]) / steps as f32, turn: [turn.sin(), turn.cos() - 1.0], over }
    }

    /// Where a point that goes with them gets to from `p`, `s` of the way
    /// through the step.
    pub(crate) fn way(&self, p: Vec3, s: f32) -> Vec3 {
        let r = p - self.middle[0].lerp(self.middle[1], s);
        if let Some(q) = self.over {
            return self.along + q * r - r;
        }
        let [sin, cos] = self.turn;
        self.along + Vec3::new(r.x * cos + r.z * sin, 0.0, r.z * cos - r.x * sin)
    }
}

fn blend(q: [Vec3; 3], w: Vec3) -> Vec3 {
    q[0] * w.x + q[1] * w.y + q[2] * w.z
}

fn bounds(p: &[Vec3], more: f32) -> (Vec3, Vec3) {
    let (lo, hi) = p.iter().fold((Vec3::MAX, Vec3::MIN), |(a, b), p| (a.min(*p), b.max(*p)));
    (lo - more, hi + more)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::{Panel, sew};

    /// A cloth `w` x `h`, its left and right sides open, as one flat sheet.
    fn sheet(w: f32, h: f32, edge: f32) -> Sewn {
        let mut p = Panel::default();
        p.go(true, &[Vec2::new(0.0, 0.0), Vec2::new(w, 0.0), Vec2::new(w, h), Vec2::new(0.0, h)]);
        let mut s = sew(&p, &Panel::default(), edge, 0.0, &|_| 0.0);
        s.edge.iter_mut().for_each(|e| *e = [1.0; 4]);
        s
    }

    #[test]
    fn a_strip_stretches_as_much_as_its_threads_say() {
        // 20 cm wide, 40 cm long, jersey, with 100 g along the bottom.
        let g = sheet(0.2, 0.4, 0.02);
        let mut c = Cloth::new();
        c.wear(&g, &Fabric::JERSEY);
        let low: Vec<usize> = (0..g.at.len()).filter(|i| g.at[*i].y < 1e-4).collect();
        for i in 0..g.at.len() {
            if g.at[i].y > 0.4 - 1e-4 {
                c.light[i] = 0.0;
            }
        }
        for i in &low {
            c.light[*i] = 10.0 * low.len() as f32;
        }
        c.drag = 8.0;
        // One pass over the threads per small step leaves them too soft by a part
        // that goes with the square of the step.
        c.rate = 9600.0;
        for _ in 0..40 {
            c.step(&Body::default(), 1.0 / 60.0);
        }
        let long = -low.iter().map(|i| c.at[*i].y).sum::<f32>() / low.len() as f32;
        let hooke = 0.4 * 0.981 / (0.2 * Fabric::JERSEY.pull[1]);
        assert!((long / hooke - 1.0).abs() < 0.15, "{long} m, Hooke says {hooke} m");
    }

    #[test]
    fn linen_keeps_its_creases_and_new_cloth_hangs_flat() {
        let g = sheet(0.24, 0.24, 0.012);
        let rough = |high: f32| {
            let mut c = Cloth::new();
            c.wear(&g, &Fabric::LINEN);
            for i in 0..g.at.len() {
                if g.at[i].y > 0.24 - 1e-4 {
                    c.light[i] = 0.0;
                }
            }
            c.crumple(&g, 0, high, 1);
            (0..30).for_each(|_| c.step(&Body::default(), 1.0 / 60.0));
            assert_eq!(c.crossings(), 0);
            (c.at.iter().map(|p| p.z * p.z).sum::<f32>() / c.at.len() as f32).sqrt()
        };
        let (flat, creased) = (rough(0.0), rough(0.012));
        assert!(flat < 1e-4 && creased > 5e-4, "{flat} {creased}");
    }

    #[test]
    fn skin_stays_under_the_cloth() {
        let g = sheet(0.2, 0.2, 0.02);
        let mut c = Cloth::new();
        c.wear(&g, &Fabric::SATIN);
        // a little in front of the cloth, well behind it, and beside it
        let mut skin = [Vec3::new(0.1, -0.1, 0.003), Vec3::new(0.1, -0.1, -0.012), Vec3::new(0.21, -0.1, 0.003)];
        for p in &mut skin {
            p.y = g.at.iter().map(|q| q.y).sum::<f32>() / g.at.len() as f32;
        }
        let was = skin;
        c.tuck(&mut skin, &[Vec3::Z; 3], 0.002);
        assert!((skin[0].z + 0.002).abs() < 1e-5, "{}", skin[0]);
        assert_eq!(skin[1..], was[1..]);
    }

    #[test]
    fn a_wearer_goes_and_turns_as_a_whole() {
        let from = vec![Vec3::new(1.0, 0.0, 0.0), Vec3::new(-1.0, 1.0, 0.0), Vec3::new(0.0, 2.0, 0.5), Vec3::new(0.2, 1.0, -0.5)];
        let (turn, go) = (bevy_math::Quat::from_rotation_y(0.1), Vec3::new(0.3, 0.0, 0.1));
        let to: Vec<Vec3> = from.iter().map(|p| turn * *p + go).collect();
        let body = Body { from: from.clone(), to: to.clone(), tris: vec![] };
        let whole = Whole::new(&body, 20);
        for (mut p, end) in from.into_iter().zip(to) {
            for k in 0..20 {
                p += whole.way(p, k as f32 / 20.0);
            }
            assert!(p.distance(end) < 1e-3, "{p} instead of {end}");
        }
    }

    #[test]
    fn clothes_go_head_over_heels_with_their_wearer() {
        let from = vec![Vec3::new(1.0, 0.0, 0.0), Vec3::new(-1.0, 1.0, 0.0), Vec3::new(0.0, 2.0, 0.5), Vec3::new(0.2, 1.0, -0.5)];
        let (turn, go) = (Quat::from_rotation_x(0.16) * Quat::from_rotation_y(0.05), Vec3::new(0.1, -0.1, 0.2));
        let to: Vec<Vec3> = from.iter().map(|p| turn * *p + go).collect();
        let body = Body { from: from.clone(), to: to.clone(), tris: vec![] };
        let whole = Whole::new(&body, 20);
        for (mut p, end) in from.into_iter().zip(to) {
            for k in 0..20 {
                p += whole.way(p, k as f32 / 20.0);
            }
            assert!(p.distance(end) < 2e-2, "{p} instead of {end}");
        }
    }

    #[test]
    fn a_band_that_closes_slowly_presses_down_what_is_under_it() {
        let floor: Vec<Vec3> = [[-1.0, -1.0], [-1.0, 1.0], [1.0, 1.0], [1.0, -1.0]].map(|[x, z]| Vec3::new(x, 0.0, z)).to_vec();
        let body = Body { from: floor.clone(), to: floor, tris: vec![[0, 1, 2], [0, 2, 3]] };
        let lying = |edge: f32, high: f32| {
            let mut s = sheet(0.2, 0.2, edge);
            s.at.iter_mut().for_each(|p| *p = Vec3::new(p.x, high, -p.y));
            s
        };
        let mut c = Cloth::new();
        c.wear(&lying(0.02, 0.010), &Fabric::POPLIN);
        let from = c.wear(&lying(0.023, 0.020), &Fabric::SUITING) as u32;
        let band = from..c.at.len() as u32;
        c.strap(band.clone(), &body);
        for _ in 0..20 {
            c.tighten(band.clone(), 0.0015, 0.004);
            c.step(&body, 1.0 / 60.0);
        }
        let high = c.at[from as usize..].iter().map(|p| p.y).fold(0.0, f32::max);
        assert!(high < 0.007, "{high} m off");
        assert_eq!(c.crossings(), 0);
    }

    #[test]
    fn cloth_in_a_heap_does_not_pass_through_itself() {
        // A long ribbon falls on its end and folds up in layers.
        let mut g = sheet(0.10, 0.5, 0.012);
        for p in &mut g.at {
            *p = Vec3::new(p.x, p.y + 0.02, 0.004 * (p.y * 30.0).sin());
        }
        let mut c = Cloth::new();
        c.wear(&g, &Fabric::SATIN);
        let at = vec![Vec3::new(-1.0, 0.0, -1.0), Vec3::new(-1.0, 0.0, 1.0), Vec3::new(1.0, 0.0, 1.0), Vec3::new(1.0, 0.0, -1.0)];
        let floor = Body { from: at.clone(), to: at, tris: vec![[0, 1, 2], [0, 2, 3]] };
        for k in 0..60 {
            c.step(&floor, 1.0 / 60.0);
            if k % 6 == 0 {
                assert_eq!(c.crossings(), 0, "frame {k}");
            }
        }
        let top = c.at.iter().map(|p| p.y).fold(0.0, f32::max);
        assert!(top < 0.12 && c.at.iter().all(|p| p.y > -0.001), "lies {top} m high");
        let upper = c.at.iter().filter(|p| p.y > 0.0026).count();
        assert!(upper > c.at.len() / 8, "only {upper} of {} points lie on others", c.at.len());
    }

    /// Two plates that face each other, 2 mm apart, let a sleeve between them; one alone stays.
    #[test]
    fn flesh_makes_room_for_a_sleeve() {
        let plate = |z: f32, up: bool, from: u32| {
            let at: Vec<Vec3> = (0..121).map(|i| Vec3::new((i % 11) as f32 * 0.01, (i / 11) as f32 * 0.01, z)).collect();
            let tris: Vec<[u32; 3]> = (0..100).flat_map(|k| {
                let a = from + k / 10 * 11 + k % 10;
                let t = [[a, a + 1, a + 12], [a, a + 12, a + 11]];
                t.map(|[a, b, c]| if up { [a, b, c] } else { [a, c, b] })
            }).collect();
            (at, tris)
        };
        let ((mut at, mut tris), (more, other)) = (plate(0.0, true, 0), plate(0.002, false, 121));
        let mut alone = at.clone();
        make_room(&mut alone, &tris, 0.008, &[true; 121]);
        assert_eq!(alone, at);
        at.extend(more);
        tris.extend(other);
        make_room(&mut at, &tris, 0.008, &[true; 242]);
        assert!((at[121 + 60].z - at[60].z - 0.008).abs() < 1e-4, "{}", at[121 + 60].z - at[60].z);
    }

    #[test]
    fn cached_body_tree_and_scratch_match_fresh_steps() {
        let plate = |cells: u32, y: f32, tilt: f32| {
            let side = cells + 1;
            let at: Vec<Vec3> = (0..side * side)
                .map(|i| {
                    let (x, z) = ((i % side) as f32 / cells as f32 - 0.5, (i / side) as f32 / cells as f32 - 0.5);
                    Vec3::new(x, y + x * tilt, z)
                })
                .collect();
            let tris: Vec<[u32; 3]> = (0..cells * cells)
                .flat_map(|k| {
                    let a = k / cells * side + k % cells;
                    [[a, a + side, a + side + 1], [a, a + side + 1, a + 1]]
                })
                .collect();
            (at, tris)
        };
        let mut g = sheet(0.14, 0.14, 0.02);
        for p in &mut g.at {
            let (x, z) = (p.x - 0.07, p.y - 0.07);
            *p = Vec3::new(x, 0.006 + x * 0.04, z);
        }
        let (from0, tris2) = plate(1, 0.0, 0.04);
        let (to0, _) = plate(1, 0.002, 0.04);
        let body0 = Body { from: from0, to: to0, tris: tris2 };

        let mut cached = Cloth::new();
        cached.wear(&g, &Fabric::LINEN);
        let held_pts: Vec<u32> = (0..g.at.len() as u32).filter(|i| g.at[*i as usize].x < -0.055).collect();
        cached.hold(held_pts.into_iter(), &body0);
        let mut fresh = cached.clone();

        for frame in 0..10 {
            let y0 = frame as f32 * 0.002;
            let y1 = y0 + 0.002;
            if frame == 5 {
                cached.let_go();
                fresh.let_go();
            }
            let (body, expect_tris) = match frame {
                5 => (Body::default(), 2),
                6..=7 => {
                    let (from, tris) = plate(4, y0, 0.03);
                    let (to, _) = plate(4, y1, 0.03);
                    (Body { from, to, tris }, 32)
                }
                8..=9 => {
                    let (from, mut tris) = plate(4, y0, -0.02);
                    let (to, _) = plate(4, y1, -0.02);
                    tris.reverse();
                    (Body { from, to, tris }, 32)
                }
                _ => {
                    let (from, tris) = plate(1, y0, 0.04);
                    let (to, _) = plate(1, y1, 0.04);
                    (Body { from, to, tris }, 2)
                }
            };
            fresh.body_tree = Tree::default();
            fresh.body_key = BodyKey::default();
            fresh.scratch = Scratch::default();

            cached.step(&body, 1.0 / 60.0);
            fresh.step(&body, 1.0 / 60.0);

            assert_eq!(cached.body_tree.item_count(), expect_tris, "frame {frame}");
            if frame != 5 {
                assert_eq!(cached.body_key, BodyKey::of(&body), "frame {frame}");
            }
            assert_eq!(cached.crossings(), 0, "frame {frame}");
            assert_eq!(cached.scratch.was.len(), cached.at.len());
            assert_eq!(cached.scratch.skin.len(), cached.at.len());
            assert_eq!(cached.scratch.push.len(), cached.at.len());
            assert_eq!(cached.scratch.held_l.len(), cached.weave.len());
            assert_eq!(cached.scratch.all.len(), cached.at.len());
            assert_eq!(cached.scratch.go.len(), cached.at.len());
            assert_eq!(cached.scratch.part.len(), cached.at.len());

            let max_diff = cached
                .at
                .iter()
                .zip(&fresh.at)
                .map(|(a, b)| a.distance(*b))
                .fold(0.0f32, f32::max);
            assert!(max_diff < 1e-5, "frame {frame}: max_diff={max_diff}");
        }
    }

    #[test]
    fn near_parallel_seg_prefilter_is_conservative() {
        let (p0, p1) = (Vec3::new(0.0, 0.0, 0.0), Vec3::new(0.1, 0.0, 0.0));
        let (q0, q1) = (Vec3::new(0.0, 0.01359, 0.0), Vec3::new(0.1, 0.01368, 0.0));
        let reach = 0.0136f32;
        let reach_sq = reach * reach;
        let reach_pad_sq = (reach + 2e-5) * (reach + 2e-5);
        assert!(between_edges(p0, p1, q0, q1).2.length_squared() < reach_sq);
        assert!(
            seg_seg_dist_sq_f32(p0, p1, q0, q1) <= reach_pad_sq,
            "prefilter dropped a valid near-parallel candidate"
        );
        // Well-conditioned far pair is still rejected.
        let (r0, r1) = (Vec3::new(0.0, 0.2, 0.0), Vec3::new(0.0, 0.2, 0.1));
        assert!(seg_seg_dist_sq_f32(p0, p1, r0, r1) > reach_pad_sq);
    }
}
