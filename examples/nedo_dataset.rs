// This Source Code Form is subject to the terms of the Mozilla Public
// License, v. 2.0. If a copy of the MPL was not distributed with this
// file, You can obtain one at https://mozilla.org/MPL/2.0/.

//! Exports real Savile training samples (`Design` + `Measures::mannequin()`)
//! in the JSON format consumed by `tools/train_nedo.py --data`:
//!   `cargo run --locked --example nedo_dataset -- target/nedo_dataset.json`

use bevy_math::{Vec2, Vec3};
use savile::nedo::export_training_sample_json;
use savile::{Arms, Body, Cloth, Design, Fabric, Line, Lower, Measures, Top};
use std::path::PathBuf;

/// Watertight mannequin mesh matching `Measures::mannequin()` tube radii.
fn mannequin_body() -> (Measures, Body) {
    let measures = Measures::mannequin();
    let mut verts = Vec::new();
    let mut tris = Vec::new();
    const SEGS: usize = 20;

    let mut add_tube = |rings: usize, sample: &dyn Fn(usize) -> (Vec3, Vec2, Vec3)| {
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

    add_tube(20, &|k| {
        let y = 0.84 + k as f32 * (79.0 * 0.0085 / 19.0);
        let waist = (-((y - 1.10) / 0.10f32).powi(2)).exp();
        let neck = ((y - 1.42) / 0.06).clamp(0.0, 1.0);
        (
            Vec3::Y * y,
            Vec2::new(0.165 - 0.030 * waist - 0.105 * neck, 0.115 - 0.02 * waist - 0.05 * neck),
            Vec3::Y,
        )
    });
    for side in [-1.0f32, 1.0f32] {
        add_tube(20, &|k| {
            let y = 0.06 + k as f32 * (99.0 * 0.0079 / 19.0);
            (Vec3::new(side * 0.095, y, 0.0), Vec2::splat(0.045 + 0.035 * y / 0.84), Vec3::Y)
        });
        add_tube(15, &|k| {
            let t = k as f32 / 14.0;
            (
                Vec3::new(side * (0.17 + 0.50 * t), 1.40 - 0.30 * t, 0.0),
                Vec2::splat(0.050 - 0.022 * t),
                Vec3::new(side * 0.5, -0.3, 0.0),
            )
        });
    }

    let body = Body { from: verts.clone(), to: verts, tris };
    (measures, body)
}

fn pin_shoulders(cloth: &mut Cloth, band: f32) {
    let top = cloth.at.iter().map(|p| p.y).fold(f32::NEG_INFINITY, f32::max);
    for (i, p) in cloth.at.iter().enumerate() {
        if p.y >= top - band {
            cloth.light[i] = 0.0;
        }
    }
}

fn main() {
    let out_path = std::env::args_os()
        .nth(1)
        .map_or_else(|| PathBuf::from("target/nedo_dataset.json"), PathBuf::from);
    if let Some(parent) = out_path.parent()
        && !parent.as_os_str().is_empty()
    {
        std::fs::create_dir_all(parent).expect("create dataset output dir");
    }

    let (measures, body) = mannequin_body();
    let dt = 1.0 / 60.0;

    // Sample 1 & 2 preserved from v1/v2 dataset for apples-to-apples comparison.
    let tee_design = Design { edge: 0.04, ..Design::default() };
    let mut tee = Cloth::new();
    tee.wear(&tee_design.cut(&measures), &Fabric::JERSEY);
    pin_shoulders(&mut tee, 0.025);

    let linen_design = Design {
        top: Top::Neck { line: Line::Vee, wide: 0.095, front: 0.14, back: 0.02 },
        arms: Arms::Sleeve { long: 0.55, wide: 0.06 },
        edge: 0.045,
        ..Design::default()
    };
    let mut linen = Cloth::new();
    linen.wear(&linen_design.cut(&measures), &Fabric::LINEN);
    pin_shoulders(&mut linen, 0.025);

    // Sample 3: existing Savile trousers pattern in stiff TWILL, pinned at waistband.
    let trousers_design = Design {
        top: Top::Waist { rise: 0.0 },
        lower: Lower::Legs { to: 3.0, close: 0.5, ease: 0.08, flare: 0.0 },
        edge: 0.045,
        ..Design::default()
    };
    let mut trousers = Cloth::new();
    trousers.wear(&trousers_design.cut(&measures), &Fabric::TWILL);
    pin_shoulders(&mut trousers, 0.03);

    // Sample 4: existing Savile strap dress pattern in draped RAYON, pinned at straps.
    let dress_design = Design {
        top: Top::Neck { line: Line::Square, wide: 0.09, front: 0.12, back: 0.08 },
        arms: Arms::Strap(0.04),
        fit: 0.7,
        lower: Lower::Hem { to: 1.6, flare: 0.4 },
        edge: 0.045,
        ..Design::default()
    };
    let mut dress = Cloth::new();
    dress.wear(&dress_design.cut(&measures), &Fabric::RAYON);
    pin_shoulders(&mut dress, 0.025);

    for (label, cloth) in [
        ("mannequin_jersey_tee", &tee),
        ("mannequin_linen_shirt", &linen),
        ("mannequin_twill_trousers", &trousers),
        ("mannequin_rayon_dress", &dress),
    ] {
        assert_eq!(cloth.crossings(), 0, "{label} initial garment has crossings");
    }

    let s1 = export_training_sample_json("mannequin_jersey_tee", &tee, Some(&body), dt);
    let s2 = export_training_sample_json("mannequin_linen_shirt", &linen, Some(&body), dt);
    let s3 = export_training_sample_json("mannequin_twill_trousers", &trousers, Some(&body), dt);
    let s4 = export_training_sample_json("mannequin_rayon_dress", &dress, Some(&body), dt);
    let json = format!("{{\"schema\":\"savile-nedo-dataset-v1\",\"samples\":[{s1},{s2},{s3},{s4}]}}");

    std::fs::write(&out_path, &json).expect("write dataset json");
    println!(
        "wrote {} ({} bytes, 4 samples: tee={}v/{}t, linen={}v/{}t, trousers={}v/{}t, dress={}v/{}t, body={}v/{}t)",
        out_path.display(),
        json.len(),
        tee.at.len(),
        tee.tris.len(),
        linen.at.len(),
        linen.tris.len(),
        trousers.at.len(),
        trousers.tris.len(),
        dress.at.len(),
        dress.tris.len(),
        body.from.len(),
        body.tris.len()
    );
}
