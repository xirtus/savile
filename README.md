# Savile

Clothes made the way a tailor makes them: measure the person, draw the pieces, sew them, and let the cloth hang.
Everything is numbers and rules in Rust. There are no downloaded garments in it.

![The pieces of a fitted dress shirt, with darts, cuffs and a curved hem. Edges with the same number are sewn together.](pictures/dress-shirt.svg)

*A fitted T-shirt, drawn by Savile. Edges with the same number are sewn together.*

## What it does

- **Measures a body.** Give it the skin of any person as points and triangles. It finds chest, waist, hips, armpits, arms,
  legs, and the way round between the legs.
- **Draws real pieces.** Shirts with a sleeve set into an armhole, where the top of the sleeve is worked out until it fits.
  Jeans from four pieces, whose back reaches further between the legs than the front.
- **Fits as close as you like.** From loose and boxy to stretch cotton and stretch denim that follow the body. Fitted and
  loose cuts live side by side.
- **Real cloth.** Jersey, poplin, denim, satin, leather and more, each with its own weight, stretch, stiffness and creases.
- **Folds never pass through each other,** nor through the body or the clothes underneath.
- **Finishes the garment.** Collars, buttons, zips, pockets, belts, ties and shoes, laid on the cloth after it has fallen.
- **Checks itself.** `Pattern::misfits()` names seams whose two edges don't fit; `Pattern::svg()` draws the pieces.

## Use it

```toml
savile = { git = "https://github.com/xirtus/savile", rev = "..." }
```

```rust
use savile::{Block, Body, Cloth, Design, Fabric, Measures};

let person = Measures::mannequin(); // or Measures::new(skin, joints).with_faces(&triangles)
let shirt = Design { block: Some(Block::TEE), ..Design::default() };

std::fs::write("shirt.svg", shirt.pattern(&person).unwrap().svg())?; // its flat pieces

let mut cloth = Cloth::new();
cloth.wear(&shirt.cut(&person), &Fabric::JERSEY); // sewn, round the body
cloth.step(&body, 1.0 / 60.0);                    // falls, rubs and folds on a moving Body
```

Draw the pieces of our first cuts: `cargo run --example pattern -- FOLDER`.

A wardrobe of more than 60 finished garments, the people who wear them and the pictures are made in our game engine
[Foreplay](https://github.com/xirtus/Foreplay): see its
[Making clothes](https://github.com/xirtus/Foreplay/blob/master/docs/MAKING_CLOTHES.md).

## Where it stands

| | |
|---|---|
| Loose clothes: shirts, dresses, skirts, trousers, hoodies, jackets | work |
| Stretch shirts and fitted T-shirts with set-in sleeves | new, being refined |
| Skinny and bootcut jeans in stretch denim | new, being refined |
| Fitted dress shirt with yoke, darts, cuffs and collar stand | next |
| Pattern screen: draw, edit and sew the pieces beside the person | next |
| Pictures of finished clothes on people | when the clothes are finished |

The plan, what was measured and what is still a guess: [docs/DESIGN.md](docs/DESIGN.md).

## Thanks

Savile learned from [GarmentCode](https://github.com/maria-korosteleva/GarmentCode) (sewing patterns as programs; how trouser
pieces share out hips and thigh), [FreeSewing](https://github.com/freesewing/freesewing) (ease, and solving the sleeve) and
[FashionCraft](https://github.com/opopina/fashioncraft) (a pattern board beside a person). The way folds are kept apart follows
the ideas of Offset Geometric Contact (Chen, Hsu, Liu, Macklin, Yang, Yuksel 2025) and penetration-free projective dynamics
(Lan et al. 2022). The code is our own.

## Licence

[MPL-2.0](LICENSE): use it in any game, also a closed one; changes to Savile itself stay open.
