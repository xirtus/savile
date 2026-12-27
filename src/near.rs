// This Source Code Form is subject to the terms of the Mozilla Public
// License, v. 2.0. If a copy of the MPL was not distributed with this
// file, You can obtain one at https://mozilla.org/MPL/2.0/.

//! What lies near what: closest points between points, edges and triangles, and
//! a tree of boxes to find them quickly.
//!
//! The closest points are worked out in double precision: across a gap of a
//! hundredth of a millimetre the direction must hold for a whole triangle.

use bevy_math::{DVec3, Vec3};

/// Weights of the point of triangle `abc` closest to `p`, and the way from
/// there to `p`.
#[must_use]
pub fn on_triangle(p: Vec3, a: Vec3, b: Vec3, c: Vec3) -> (Vec3, Vec3) {
    let [p, a, b, c] = [p, a, b, c].map(Vec3::as_dvec3);
    let w = weights(p, a, b, c);
    (w.as_vec3(), (p - (a * w.x + b * w.y + c * w.z)).as_vec3())
}

fn weights(p: DVec3, a: DVec3, b: DVec3, c: DVec3) -> DVec3 {
    let (ab, ac, ap) = (b - a, c - a, p - a);
    let (d1, d2) = (ab.dot(ap), ac.dot(ap));
    if d1 <= 0.0 && d2 <= 0.0 {
        return DVec3::X;
    }
    let bp = p - b;
    let (d3, d4) = (ab.dot(bp), ac.dot(bp));
    if d3 >= 0.0 && d4 <= d3 {
        return DVec3::Y;
    }
    let vc = d1 * d4 - d3 * d2;
    if vc <= 0.0 && d1 >= 0.0 && d3 <= 0.0 {
        let v = d1 / (d1 - d3).max(1e-20);
        return DVec3::new(1.0 - v, v, 0.0);
    }
    let cp = p - c;
    let (d5, d6) = (ab.dot(cp), ac.dot(cp));
    if d6 >= 0.0 && d5 <= d6 {
        return DVec3::Z;
    }
    let vb = d5 * d2 - d1 * d6;
    if vb <= 0.0 && d2 >= 0.0 && d6 <= 0.0 {
        let w = d2 / (d2 - d6).max(1e-20);
        return DVec3::new(1.0 - w, 0.0, w);
    }
    let va = d3 * d6 - d5 * d4;
    if va <= 0.0 && d4 - d3 >= 0.0 && d5 - d6 >= 0.0 {
        let w = (d4 - d3) / ((d4 - d3) + (d5 - d6)).max(1e-20);
        return DVec3::new(0.0, 1.0 - w, w);
    }
    let k = 1.0 / (va + vb + vc).max(1e-30);
    DVec3::new(1.0 - (vb + vc) * k, vb * k, vc * k)
}

/// How far along `p0 p1` and `q0 q1` the two edges come closest, each 0..1,
/// and the way there from the second to the first.
#[must_use]
pub fn between_edges(p0: Vec3, p1: Vec3, q0: Vec3, q1: Vec3) -> (f32, f32, Vec3) {
    let [p0, p1, q0, q1] = [p0, p1, q0, q1].map(Vec3::as_dvec3);
    let (s, t) = along(p0, p1, q0, q1);
    (s as f32, t as f32, (p0.lerp(p1, s) - q0.lerp(q1, t)).as_vec3())
}

fn along(p0: DVec3, p1: DVec3, q0: DVec3, q1: DVec3) -> (f64, f64) {
    let (d1, d2, r) = (p1 - p0, q1 - q0, p0 - q0);
    let (a, e, f) = (d1.length_squared(), d2.length_squared(), d2.dot(r));
    if a < 1e-14 || e < 1e-14 {
        return (0.0, 0.0);
    }
    let (c, b) = (d1.dot(r), d1.dot(d2));
    let den = a * e - b * b;
    let s = if den > 1e-11 * a * e { ((b * f - c * e) / den).clamp(0.0, 1.0) } else { 0.5 };
    let t = (b * s + f) / e;
    if t < 0.0 {
        ((-c / a).clamp(0.0, 1.0), 0.0)
    } else if t > 1.0 {
        (((b - c) / a).clamp(0.0, 1.0), 1.0)
    } else {
        (s, t)
    }
}

/// Does segment `p q` go through triangle `abc`?
#[must_use]
pub fn pierces(p: Vec3, q: Vec3, a: Vec3, b: Vec3, c: Vec3) -> bool {
    let [p, q, a, b, c] = [p, q, a, b, c].map(Vec3::as_dvec3);
    let vol = |a: DVec3, b: DVec3, c: DVec3, d: DVec3| (b - a).cross(c - a).dot(d - a);
    if vol(a, b, c, p) * vol(a, b, c, q) >= 0.0 {
        return false;
    }
    let (x, y, z) = (vol(p, q, a, b), vol(p, q, b, c), vol(p, q, c, a));
    (x > 0.0 && y > 0.0 && z > 0.0) || (x < 0.0 && y < 0.0 && z < 0.0)
}

#[derive(Clone, Copy, Debug)]
struct Node {
    lo: Vec3,
    hi: Vec3,
    /// First child, or first item of a leaf.
    at: u32,
    /// Items in a leaf, 0 for a branch.
    n: u32,
}

/// A tree of boxes round items that move but keep their number.
#[derive(Clone, Debug, Default)]
pub struct Tree {
    nodes: Vec<Node>,
    items: Vec<u32>,
}

impl Tree {
    /// `bounds(i)` is the box of item `i`.
    #[must_use]
    pub fn new(n: usize, bounds: impl Fn(u32) -> (Vec3, Vec3)) -> Self {
        let mut t = Self { nodes: vec![Node { lo: Vec3::ZERO, hi: Vec3::ZERO, at: 0, n: n as u32 }], items: (0..n as u32).collect() };
        let mid: Vec<Vec3> = (0..n as u32).map(|i| -> Vec3 { let (a, b) = bounds(i); a + b }).collect();
        let mut open = vec![0usize];
        while let Some(k) = open.pop() {
            let Node { at, n, .. } = t.nodes[k];
            if n <= 4 {
                continue;
            }
            let part = &mut t.items[at as usize..(at + n) as usize];
            let (lo, hi) = part.iter().fold((Vec3::MAX, Vec3::MIN), |(a, b), i| (a.min(mid[*i as usize]), b.max(mid[*i as usize])));
            let axis = (hi - lo).max_position();
            let half = n / 2;
            part.select_nth_unstable_by(half as usize, |a, b| mid[*a as usize][axis].total_cmp(&mid[*b as usize][axis]));
            let first = t.nodes.len() as u32;
            for (at, n) in [(at, half), (at + half, n - half)] {
                t.nodes.push(Node { lo: Vec3::ZERO, hi: Vec3::ZERO, at, n });
            }
            t.nodes[k].at = first;
            t.nodes[k].n = 0;
            open.extend([first as usize, first as usize + 1]);
        }
        t.refit(bounds);
        t
    }

    /// Fits the boxes to where the items are now.
    pub fn refit(&mut self, bounds: impl Fn(u32) -> (Vec3, Vec3)) {
        // children always come after their parent
        for k in (0..self.nodes.len()).rev() {
            let n = self.nodes[k];
            let (lo, hi) = if n.n > 0 {
                self.items[n.at as usize..(n.at + n.n) as usize].iter().map(|i| bounds(*i)).fold((Vec3::MAX, Vec3::MIN), |(a, b), (c, d)| (a.min(c), b.max(d)))
            } else if self.items.is_empty() {
                (Vec3::MAX, Vec3::MIN)
            } else {
                let (a, b) = (self.nodes[n.at as usize], self.nodes[n.at as usize + 1]);
                (a.lo.min(b.lo), a.hi.max(b.hi))
            };
            (self.nodes[k].lo, self.nodes[k].hi) = (lo, hi);
        }
    }

    /// How many items are in the tree.
    #[must_use]
    pub fn item_count(&self) -> usize {
        self.items.len()
    }

    /// Calls `f` with every item in a leaf whose box touches `lo..hi`.
    pub fn touching(&self, lo: Vec3, hi: Vec3, mut f: impl FnMut(u32)) {
        if self.items.is_empty() || self.nodes.is_empty() {
            return;
        }
        let mut open = [0u32; 64];
        let mut n = 1;
        while n > 0 {
            n -= 1;
            let k = self.nodes[open[n] as usize];
            if k.lo.cmpgt(hi).any() || k.hi.cmplt(lo).any() {
                continue;
            }
            if k.n > 0 {
                self.items[k.at as usize..(k.at + k.n) as usize].iter().for_each(|i| f(*i));
            } else {
                open[n] = k.at;
                open[n + 1] = k.at + 1;
                n += 2;
            }
        }
    }

    /// The item nearest to `p` within `reach`; `far(i)` is its distance.
    pub fn nearest(&self, p: Vec3, reach: f32, mut far: impl FnMut(u32) -> f32) -> Option<u32> {
        if self.items.is_empty() || self.nodes.is_empty() {
            return None;
        }
        let (mut best, mut found) = (reach, None);
        let gap = |n: &Node| (n.lo - p).max(p - n.hi).max(Vec3::ZERO).length();
        let mut open = [0u32; 64];
        let mut n = 1;
        while n > 0 {
            n -= 1;
            let k = self.nodes[open[n] as usize];
            if gap(&k) >= best {
                continue;
            }
            if k.n > 0 {
                for i in &self.items[k.at as usize..(k.at + k.n) as usize] {
                    let d = far(*i);
                    if d < best {
                        (best, found) = (d, Some(*i));
                    }
                }
            } else {
                let (a, b) = (k.at, k.at + 1);
                let (a, b) = if gap(&self.nodes[a as usize]) < gap(&self.nodes[b as usize]) { (b, a) } else { (a, b) };
                open[n] = a;
                open[n + 1] = b;
                n += 2;
            }
        }
        found
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn box_distance(p: Vec3, lo: Vec3, hi: Vec3) -> f32 {
        (lo - p).max(p - hi).max(Vec3::ZERO).length()
    }

    #[test]
    fn refit_matches_fresh_tree_on_moved_items() {
        let make_boxes = |step: u32| -> Vec<(Vec3, Vec3)> {
            (0..64u32)
                .map(|i| {
                    let mut h = i.wrapping_mul(0x9e37_79b1) ^ step.wrapping_mul(0x85eb_ca77);
                    h = (h ^ (h >> 15)).wrapping_mul(0x2c1b_3c6d);
                    let f = |s: u32| ((h.wrapping_shr(s) & 0xff) as f32) / 255.0;
                    let c = Vec3::new(f(0) * 4.0 - 2.0, f(8) * 3.0 - 1.5, f(16) * 4.0 - 2.0);
                    let r = Vec3::splat(0.05 + f(24) * 0.2);
                    (c - r, c + r)
                })
                .collect()
        };
        let initial = make_boxes(1);
        let moved = make_boxes(97);
        let mut refit_tree = Tree::new(initial.len(), |i| initial[i as usize]);
        refit_tree.refit(|i| moved[i as usize]);
        let fresh_tree = Tree::new(moved.len(), |i| moved[i as usize]);
        assert_eq!(refit_tree.item_count(), moved.len());
        assert_eq!(fresh_tree.item_count(), moved.len());

        for x in [-1.8f32, 0.0, 1.8] {
            for y in [-1.2f32, 0.1, 1.2] {
                for z in [-1.6f32, 0.2, 1.6] {
                    let p = Vec3::new(x, y, z);
                    let (lo, hi) = (p - Vec3::splat(0.45), p + Vec3::splat(0.45));
                    let overlaps = |i: u32| {
                        let (bl, bh) = moved[i as usize];
                        !bl.cmpgt(hi).any() && !bh.cmplt(lo).any()
                    };
                    let mut a = Vec::new();
                    let mut b = Vec::new();
                    refit_tree.touching(lo, hi, |i| if overlaps(i) { a.push(i); });
                    fresh_tree.touching(lo, hi, |i| if overlaps(i) { b.push(i); });
                    a.sort_unstable();
                    b.sort_unstable();
                    let brute: Vec<u32> = (0..moved.len() as u32).filter(|&i| overlaps(i)).collect();
                    assert_eq!(a, brute);
                    assert_eq!(b, brute);

                    for reach in [0.0f32, 0.3, 1.0, 10.0] {
                        let dist = |i: u32| {
                            let (bl, bh) = moved[i as usize];
                            box_distance(p, bl, bh)
                        };
                        let ra = refit_tree.nearest(p, reach, dist);
                        let rb = fresh_tree.nearest(p, reach, dist);
                        let expected = (0..moved.len() as u32)
                            .map(|i| (i, dist(i)))
                            .filter(|&(_, d)| d < reach)
                            .min_by(|x, y| x.1.total_cmp(&y.1));
                        match (ra, rb, expected) {
                            (Some(ia), Some(ib), Some((_, d))) => {
                                assert!((dist(ia) - d).abs() < 1e-6);
                                assert!((dist(ib) - d).abs() < 1e-6);
                            }
                            (None, None, None) => {}
                            _ => panic!("mismatch at {p} reach {reach}: {ra:?} vs {rb:?} vs {expected:?}"),
                        }
                    }
                }
            }
        }
    }

    #[test]
    fn empty_and_single_item_trees_are_safe() {
        let mut def = Tree::default();
        assert_eq!(def.item_count(), 0);
        def.refit(|_| (Vec3::ZERO, Vec3::ONE));
        def.touching(Vec3::NEG_ONE, Vec3::ONE, |_| panic!("unexpected hit"));
        assert_eq!(def.nearest(Vec3::ZERO, 10.0, |_| 0.0), None);

        let mut empty = Tree::new(0, |_| (Vec3::ZERO, Vec3::ONE));
        assert_eq!(empty.item_count(), 0);
        empty.refit(|_| (Vec3::ZERO, Vec3::ONE));
        empty.touching(Vec3::NEG_ONE, Vec3::ONE, |_| panic!("unexpected hit"));
        assert_eq!(empty.nearest(Vec3::ZERO, 10.0, |_| 0.0), None);

        let mut single = Tree::new(1, |_| (Vec3::ZERO, Vec3::ONE));
        assert_eq!(single.item_count(), 1);
        single.refit(|_| (Vec3::splat(5.0), Vec3::splat(6.0)));
        let mut hits = Vec::new();
        single.touching(Vec3::ZERO, Vec3::ONE, |i| hits.push(i));
        assert!(hits.is_empty());
        single.touching(Vec3::splat(5.5), Vec3::splat(5.5), |i| hits.push(i));
        assert_eq!(hits, vec![0]);
        assert_eq!(single.nearest(Vec3::splat(5.5), 1.0, |_| 0.25), Some(0));
        assert_eq!(single.nearest(Vec3::ZERO, 1.0, |_| 0.25), None);
    }
}
