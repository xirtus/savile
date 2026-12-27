# Working on Savile

- Savile is our one clothing tool (it was `foreplay-drape`). Every game takes it from here; never write a second one.
- Read `README.md` and `docs/DESIGN.md` first. The next steps and who works on them: the handover issue, see `docs/DESIGN.md`.
- **Both loose and fitted clothes stay.** New cuts come beside the old ones. A change must not alter how an old garment is cut.
- Real cuts first: measure how real clothes are cut before you make a new garment. Write down what was measured and what is a guess.
- After every change to cutting or cloth: `cargo test`, then look at it on finished people with Foreplay's example `dressed`
  (front, side and back, several bodies), and raise `MADE` in Foreplay's `crates/foreplay-people/src/attire.rs`.
- Foreplay names one version of Savile in its root `Cargo.toml`. `scripts/roll.py --to savile` there moves it to the newest.
- This repository is public: no downloaded or bought models, patterns or textures, no private paths, keys or emails.
- MPL-2.0. Nothing from GPL sources goes in. Code from MIT or Apache sources keeps its notice.
- `main` takes pull requests with green checks.
