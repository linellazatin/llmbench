Build a single self-contained HTML file named `index.html` implementing a playable, zero-dependency, deterministic factory-logistics and power-grid simulation game called **Copperline Switchyard**.

Everything — HTML, CSS, JavaScript, procedural Web Audio synthesis, and procedural Canvas2D textures — must live in that one file. Zero external URLs, zero CDN imports, zero base64 asset dumps, zero TODO stubs or placeholder functions. The file must open in a browser and run cleanly with zero console errors.

## 1. Core simulation engine (decoupled from rendering)

- Run all simulation logic inside a pure headless module (`SimEngine`) with no DOM dependencies, so it can be extracted and run under Node for testing.
- Fixed timestep of 60 ticks per second (`dt = 1 / 60`), frame-delta clamping (max 0.1 s per animation frame), and speed controls 0x, 1x, 2x, 4x.
- Seeded PRNG (mulberry32) initialised from a visible seed input. Identical seeds plus identical timestamped player actions must produce identical world states.
- Deterministic state hash (FNV-1a 32-bit over tile grid, belt items, machine buffers, power-network totals, and tick count), displayed in a debug bar along with tick, supply/demand in kW, and power percentage.
- A 32x24 tile map generated procedurally from the seed, guaranteeing navigable paths connecting:
  - 2 iron ore deposits, 2 copper ore deposits, 1 coal seam (each a multi-tile cluster),
  - 1 water shoreline band (at least 18 contiguous water tiles, on the east edge),
  - 1 central Delivery Hub with a 2x2 footprint that accepts finished items and tracks quota stages.
- Do not name a tick counter `this.tick` if `tick()` is also a method: the instance property shadows the prototype method. Use a distinct counter name.

## 2. Logistics, items, and recipes

Implement exactly 8 item types: `iron_ore`, `copper_ore`, `coal`, `iron_plate`, `copper_plate`, `wire`, `circuit`, `gear`.

Implement exactly these 5 recipes:

| Machine | Inputs | Output | Time |
|---|---|---|---|
| Smelter | 1 iron_ore | 1 iron_plate | 1.5 s |
| Smelter | 1 copper_ore | 1 copper_plate | 1.5 s |
| Assembler | 1 copper_plate | 2 wire | 1.0 s |
| Assembler | 2 iron_plate | 1 gear | 1.5 s |
| Assembler | 1 iron_plate + 3 wire | 1 circuit | 2.5 s |

Assembler recipe priority: circuit, then gear, then wire. Machine input slots are capped at max 6 per ingredient; output buffers are capped at 6. A Miner placed on an ore/coal tile fills an internal buffer of 6, one item every 1.5 s of powered time, and does not push items out by itself.

Enforce exact physical belt behaviour:

- Each belt tile holds up to 3 discrete item slots spaced along its direction vector (0.0 entry to 1.0 exit) with minimum-gap enforcement (0.34) so items never overlap or teleport.
- Straight belts, automatic corner curving based on the feeding neighbour's direction, and underground belt pairs (max span 5 tiles, straight line, matching entry/exit orientation). Items emerge from the paired exit in FIFO order.
- Splitters (1x1) strictly alternate output across front and side lanes, and hold items instead of dropping them when an output backs up.
- Filter Inserters (1x1) with a configurable filter (any, or any single item type) that physically swing an arm from pickup tile to drop tile over 0.5 s. The pickup tile is the tile opposite the facing direction (the back); the drop tile is the tile the inserter faces (the front). Inserters respect machine input caps and belt slot occupancy.

## 3. Power grid and fuel loop

- Compute connected electrical networks via graph flood-fill whenever a Power Pole, Steam Generator, Miner, Smelter, Assembler, or Inserter is placed or removed. A pole links any building within 4.5 tiles (Euclidean) and poles link to each other; buildings connect only through poles.
- Steam Generators consume coal (1 every 4.0 s) plus adjacent water (1 unit/s, abstracted as adjacency) to supply 60 kW.
- Fixed consumer loads: Miner 12 kW, Smelter 18 kW, Assembler 24 kW, Inserter 4 kW.
- When total demand exceeds supply on a connected subnet, `satisfaction = supply / demand` (clamped 0..1) scales every machine and inserter progress tick on that subnet. Show brownout arcs and slowed animations when satisfaction < 1.
- Avoid the startup deadlock: the first Steam Generator placed in a world ships with 6 starter coal (a full load), and a generator only burns fuel when its network actually has demand, so starter coal survives while the player chains poles. Persist the starter-fuel flag in saves. Subsequent generators start empty.

## 4. Rendering and procedural audio

- Full-viewport HiDPI `<canvas>` (devicePixelRatio-aware), smooth camera pan (WASD / arrow keys / middle-drag) and zoom (0.6x to 2.2x anchored at cursor). Initialise the camera zoom explicitly; an undefined zoom silently breaks tile culling.
- Pre-generate offscreen `<canvas>` tile textures at startup: grass noise, ore veins, coal seams, animated water ripples, brushed-metal machines, and directional belt chevrons.
- **Directional arrows for every directional feature, placed and in ghost previews:**
  - Belts: a bold arrowhead in the flow direction, plus animated chevrons.
  - Splitters: a white front arrow and an amber side arrow.
  - Underground belts: an arrow in the facing direction on entry and exit (never a direction-independent glyph).
  - Inserters: a cyan **PICK** arrow on the back tile and an amber **DROP** arrow on the front tile, drawn on the ground and in the ghost preview, so front/back is never ambiguous.
  - Ghost build previews for all tools show a direction arrow (rotation feedback via R); poles show a radius circle labelled "links 4 tiles". Red tint on invalid placement. Underground ghost shows the pair link line. Machine facing is cosmetic — machines accept inputs from any side; state this in the guide.
- Synthesise subtle Web Audio foley, unlocked on first user gesture: placement clunk, delete pop, quota chime, and a soft brownout hum, with a mute toggle.

## 5. Progression, world management, save/load

- Three escalating Delivery Hub quota tiers:
  - Tier 1: 20 iron_plate + 20 copper_plate
  - Tier 2: 25 gear + 30 wire
  - Tier 3: 20 circuit (triggers a victory banner while letting the player keep building)
- **New World** generates a brand-new random seed (1–999999), updates the seed field, and restarts the tutorial. **Reset World** clears the factory but keeps the current seed and map exactly, preserving tutorial progress and speed.
- Full JSON Save / Load to localStorage, plus a copyable export/import text box. Validate the save schema (version, seed, tick, terrain length and values, entity types/coordinates/directions, delivered counts, tier) before applying state.
- Speed is 1x by default. The simulation is paused at 0x **only while the tutorial is active** (fresh load, New World, Begin, Restart/Replay); completing or skipping the tutorial restores 1x if the player left it at 0x. Manual speed changes during the tutorial are respected.

## 6. Tutorial (14 steps, ending with smelting and assembling)

Include a full tutorial: a persistent sidebar panel with a 9-section expandable how-to-play guide (goal, map reading, controls, power, mining and belts, inserters, smelting and assembling, delivery and quotas, saving and troubleshooting), plus a guided 14-step tour with a floating objective banner and checklist. Each step auto-selects the appropriate tool, offers a "Center on target" camera jump, and advances only when its real condition is met in the engine state (re-render on every advance — never leave the banner stale). Progress persists in localStorage. The steps, in order:

1. Welcome / Begin the tour.
2. Place a Miner on iron ore.
3. Place a Miner on coal.
4. Place a Power Pole within 4 tiles of a Miner.
5. Place a Steam Generator on grass adjacent to water.
6. Join generator and miners on one network (pole chaining).
7. Wait for the first ore (prompt to press 1x).
8. Move ore with an Inserter (PICK on the miner, DROP facing away).
9. Place a powered Smelter (same network as the generator).
10. Feed the Smelter iron ore with an inserter (smelter inputs > 0).
11. Wait for the first iron plate. Accept downstream evidence (assembler inputs or gears) as well as smelter outputs, because a fast player may consume the plate before the check runs.
12. Place a powered Assembler (same network).
13. Feed the Assembler iron plates with an inserter.
14. Wait for the first gear.

On completion, show the victory-style completion state and point the player at delivering goods to the hub. Tutorial step checks must be robust to fast play: they must not miss transient states (buffers, holdings, belt items, downstream consumption) that a quick player can clear between checks.

## 7. Built-in self-test

Include a **Run Self-Test** button that executes 5 automated assertions against fresh headless `SimEngine` instances (never disturbing the player's live factory) and prints pass/fail plus tick timings:

1. **Determinism**: two fresh runs with seed 1337 and identical scripted placements produce the exact same FNV-1a hash after 600 ticks.
2. **Belt conservation**: feeding 12 items onto a closed belt loop with a splitter preserves all 12 items after 600 ticks (zero loss, zero duplication).
3. **Brownout scaling**: a Smelter at 50% power satisfaction takes twice as many ticks to complete one recipe as at 100% (90 vs 180 ticks).
4. **Underground pairing**: items enter an underground entrance and emerge from the paired exit 4 tiles away in FIFO order.
5. **Save/load round-trip**: serialising at tick 300, restoring into a new engine, and advancing to tick 600 matches an uninterrupted 600-tick run hash.

## 8. Verification requirements (do these before finishing)

- Extract the `SimEngine` section and run the 5 self-tests headlessly under Node; all must pass.
- Open the file in a real browser (e.g. Playwright/Chromium): zero console and page errors; ticks advance; placement, save, export, and import work.
- Drive the tutorial end-to-end with real canvas clicks (not only direct engine calls): all 14 steps must advance, including an idle generator retaining all 6 starter coal while unconnected, and a powered miner buffering ore after connection.
- Screenshot placed and ghost directional arrows for belts, splitters, underground belts, and inserters; confirm PICK/DROP arrows are legible.
- Verify every recipe constant, canvas transform, input handler, and self-test assertion. Do not finish with known console errors or a tutorial that can stall.

## 9. Known traps (treat as requirements, not suggestions)

- Belt transfers must pass the item *name* (string) to downstream acceptance functions, not the belt-item object — wrapping the object corrupts every downstream item.
- A generator that burns fuel with no connected demand will strand the player in a coal deadlock; gate burning on network demand.
- Tutorial step checks that only inspect a transient buffer will be missed by fast players; accept equivalent downstream evidence.
- The first-plate check must not be the only place a tutorial can stall: every step's check must be existential over current world state, evaluated repeatedly.
- Do not regress determinism when adding tutorial-only or UI-only behaviour: tutorial state, camera, audio, and rendering must never mutate `SimEngine`.

## 10. Output requirements

- Output only the complete single-file HTML document.
- Before finishing, verify every recipe constant, canvas transform, input handler, and self-test assertion so the file opens and runs cleanly with zero console errors.

## Acceptance checklist (for the evaluator)

- [ ] Single file, no external URLs, no CDN, no base64, no stubs.
- [ ] 60 ticks/s fixed timestep, 0x/1x/2x/4x speeds, mulberry32 seed, FNV-1a hash in debug bar.
- [ ] 32x24 procedural map: 2 iron, 2 copper, 1 coal, >= 18 contiguous water tiles, 2x2 hub.
- [ ] 8 items, 5 exact recipes, belt 3-slot gap physics, splitter alternation, underground span 5 FIFO, 0.5 s inserter swing, input cap 6.
- [ ] Pole flood-fill networks, 60 kW generator, exact loads, brownout scaling, demand-gated starter coal (6).
- [ ] HiDPI canvas, pan/zoom, procedural textures, ghost previews, directional arrows everywhere (PICK/DROP), procedural audio with mute.
- [ ] 3 quota tiers, victory banner, New World (random seed) vs Reset World (same seed), validated save/load + export/import.
- [ ] 14-step tutorial to smelting and assembling, tutorial-only 0x pause, persisted progress, 9-section guide.
- [ ] Self-test 5/5 in browser and headless Node; zero console errors; tutorial completable with real clicks.
