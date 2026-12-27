// This Source Code Form is subject to the terms of the Mozilla Public
// License, v. 2.0. If a copy of the MPL was not distributed with this
// file, You can obtain one at https://mozilla.org/MPL/2.0/.

//! Draws the pieces of our first cuts for a mannequin: `cargo run --example pattern -- FOLDER`.

use savile::{Arms, Block, Design, Lower, Measures, Top, Trousers};

fn main() -> std::io::Result<()> {
    let folder = std::env::args().nth(1).unwrap_or_else(|| "target/patterns".into());
    std::fs::create_dir_all(&folder)?;
    let shirt = |block, long| Design { block: Some(block), arms: Arms::Sleeve { long, wide: 0.03 }, lower: Lower::Hem { to: 0.5, flare: 0.0 }, ..Design::default() };
    let jeans = |t: Trousers| Design { trousers: Some(t), top: Top::Waist { rise: 0.03 }, arms: Arms::Strap(0.0), lower: Lower::Legs { to: 3.0, close: 0.95, ease: 0.0, flare: t.flare.max(0.0) }, ..Design::default() };
    let all = [("fitted-t-shirt", shirt(Block::TEE, 0.36)), ("stretch-t-shirt", shirt(Block::STRETCH, 0.24)), ("dress-shirt", shirt(Block::SHIRT, 0.95)), ("fitted-blouse", shirt(Block::BLOUSE, 0.95)), ("skinny-jeans", jeans(Trousers::SKINNY)), ("bootcut-jeans", jeans(Trousers::BOOTCUT)), ("straight-jeans", jeans(Trousers::STRAIGHT))];
    let m = Measures::mannequin();
    for (name, design) in all {
        if let Some(p) = design.pattern(&m) {
            std::fs::write(format!("{folder}/{name}.svg"), p.svg())?;
        }
    }
    Ok(())
}
