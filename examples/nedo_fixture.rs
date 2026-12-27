// This Source Code Form is subject to the terms of the Mozilla Public
// License, v. 2.0. If a copy of the MPL was not distributed with this
// file, You can obtain one at https://mozilla.org/MPL/2.0/.

//! Exports a deterministic `NFIX0001` parity fixture embedding a `NEDO0001`
//! weight buffer and expected `NedoNet::forward` outputs for Python/PyTorch
//! verification:
//!   `cargo run --locked --example nedo_fixture -- target/nedo_fixture.bin`

use bevy_math::Vec3;
use savile::nedo::{MeshGraph, NedoHistory, NedoNet};
use std::path::PathBuf;

const FIXTURE_MAGIC: [u8; 8] = *b"NFIX0001";
const FIXTURE_VERSION: u32 = 1;

fn push_u32(out: &mut Vec<u8>, v: u32) {
    out.extend_from_slice(&v.to_le_bytes());
}

fn push_f32(out: &mut Vec<u8>, v: f32) {
    out.extend_from_slice(&v.to_le_bytes());
}

fn push_vec3s(out: &mut Vec<u8>, vs: &[Vec3]) {
    for v in vs {
        push_f32(out, v.x);
        push_f32(out, v.y);
        push_f32(out, v.z);
    }
}

fn main() {
    let out_path = std::env::args_os()
        .nth(1)
        .map_or_else(|| PathBuf::from("target/nedo_fixture.bin"), PathBuf::from);
    if let Some(parent) = out_path.parent()
        && !parent.as_os_str().is_empty()
    {
        std::fs::create_dir_all(parent).expect("create fixture output dir");
    }

    // Perturb ALL final head weights/biases so transpose, feature-order,
    // activation, and component-pooling bugs cannot hide behind zero-init.
    let base = NedoNet::new_deterministic(2026);
    let mut weights = base.as_flat_weights().to_vec();
    let tail_start = weights.len() - (96 * 96 + 96 + 3 * 96 + 3) - (3 * 96 + 3);
    // dir1_w [3, 96] + dir1_b [3]
    for (i, w) in weights[tail_start..tail_start + 3 * 96 + 3].iter_mut().enumerate() {
        *w = ((i as f32 * 0.37).sin()) * 0.15;
    }
    // scl1_w [3, 96] + scl1_b [3]
    let scl1_start = weights.len() - (3 * 96 + 3);
    for (i, w) in weights[scl1_start..].iter_mut().enumerate() {
        *w = ((i as f32 * 0.53).cos()) * 0.12 + 0.05;
    }
    let net = NedoNet::from_flat_weights(weights).expect("valid perturbed weights");
    let weight_bytes = net.to_bytes();

    // Two disjoint components: quad-with-diagonal (4 verts, v0 pinned) + triangle (3 verts).
    let n_verts = 7usize;
    let edges: Vec<[u32; 2]> = vec![[0, 1], [1, 2], [2, 3], [3, 0], [0, 2], [4, 5], [5, 6], [6, 4]];
    let graph = MeshGraph::from_edges(&edges, n_verts);
    assert_eq!(graph.num_components(), 2);

    let pinned = vec![true, false, false, false, false, false, false];
    let gradient: Vec<Vec3> = (0..n_verts)
        .map(|i| {
            let t = i as f32 + 1.0;
            Vec3::new((t * 0.7).sin() * 12.0, (t * 1.1).cos() * 8.5, (t * 1.7).sin() * 5.0)
        })
        .collect();
    let last_gradient: Vec<Vec3> = (0..n_verts)
        .map(|i| {
            let t = i as f32 + 1.5;
            Vec3::new((t * 0.9).cos() * 10.0, (t * 0.6).sin() * 6.0, (t * 1.3).cos() * 4.5)
        })
        .collect();
    let last_update: Vec<Vec3> = (0..n_verts)
        .map(|i| {
            let t = i as f32 + 0.5;
            Vec3::new((t * 1.2).sin() * 2.0e-4, (t * 0.8).cos() * 1.5e-4, (t * 1.9).sin() * 3.0e-4)
        })
        .collect();
    let log_scale = vec![Vec3::new(-9.2, -8.5, -9.8), Vec3::new(-7.5, -8.0, -7.1)];

    let history = NedoHistory {
        last_gradient: last_gradient.clone(),
        last_update: last_update.clone(),
        log_scale: log_scale.clone(),
    };
    let step = net.forward(&gradient, &history, &pinned, &graph);

    let mut out = Vec::new();
    out.extend_from_slice(&FIXTURE_MAGIC);
    push_u32(&mut out, FIXTURE_VERSION);
    push_u32(&mut out, n_verts as u32);
    push_u32(&mut out, edges.len() as u32);
    push_u32(&mut out, graph.num_components() as u32);
    push_u32(&mut out, weight_bytes.len() as u32);

    out.extend_from_slice(&weight_bytes);
    for &[a, b] in &edges {
        push_u32(&mut out, a);
        push_u32(&mut out, b);
    }
    for &p in &pinned {
        out.push(u8::from(p));
    }
    push_vec3s(&mut out, &gradient);
    push_vec3s(&mut out, &last_gradient);
    push_vec3s(&mut out, &last_update);
    push_vec3s(&mut out, &log_scale);
    push_vec3s(&mut out, &step.moves);
    push_vec3s(&mut out, &step.directions);
    for &a in &step.alpha {
        push_f32(&mut out, a);
    }
    push_vec3s(&mut out, &step.history.log_scale);

    std::fs::write(&out_path, &out).expect("write fixture file");
    println!(
        "wrote {} ({} bytes, {} verts, {} edges, {} components)",
        out_path.display(),
        out.len(),
        n_verts,
        edges.len(),
        graph.num_components()
    );
}
