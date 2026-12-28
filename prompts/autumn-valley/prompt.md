Build a self-contained, interactive 3D diorama titled "Autumn Valley Railway" in a single `index.html` file using Three.js (loaded via ES module import map from a CDN) with zero external textures, models, or audio files. Every mesh, procedural CanvasTexture, and animation must be generated in code.

Workflow & Build Order
- Assume you cannot open a browser yourself; after each build or revision, an external reviewer will open `index.html` and report visual defects or browser/Three.js console errors for you to fix directly in code.
- Structure the code cleanly across seven sequential build stages (implementing all seven completely in the output):
  1. Ground diorama slab and sky dome
  2. Mountains, stone viaduct, tunnel, and railway track
  3. Waterfalls, lake, winding river, wooden bridge, and water mill
  4. Autumn Valley station and village (market and clock-tower church)
  5. Hilltop stone castle
  6. Farm (barn, fenced field, and six cows)
  7. Instanced autumn trees, mountain pines, and animated birds

Landscape, Water & Landmarks
- Diorama Slab & Mountains: Build a sculpted valley slab with clean beveled sides and three distinct natural mountain peaks with ridges, rocky gullies, snow caps, and lower-slope pines, anchored near Peak A `(1, 21)` (base radius ~34, height ~44), Peak B `(2, 12)` (base radius ~25, height ~34), and Peak C `(1, 2)` (base radius ~25, height ~24) with non-clipping ridge transitions and clear separation from the railway corridor.
- Water System: Create two animated waterfalls—one cascading into a calm lake holding a wooden rowing boat and four gently gliding swans, and a second feeding a winding river/stream that passes under a wooden bridge beside a rotating water mill before dropping off the edge of the diorama slab. Use translucent water with scrolling procedural ripples and foam at waterfall bases and the slab drop-off.
- Stone Viaduct & Tunnel: Span the river with a multi-arch weathered stone viaduct whose piers seat firmly into the riverbed, and cut a stone-portaled tunnel through the far ridge.
- Autumn Valley Station & Village: Beside a straight section of track, place the Autumn Valley timber station platform with a pitched roof, bench, warm platform lanterns, and a red semaphore signal. Nearby, build a compact village containing a market with striped stalls and a church with visible clock faces on its tower.
- Castle & Farm: Place a multi-tower stone castle on an elevated rocky overlook, and a rural farm on lower meadow ground featuring a timber barn, split-rail fencing, and six cows grazing in the field.
- Foliage & Wildlife: Populate non-track, non-water zones with instanced autumn trees (amber, burnt orange, crimson), mountain pines, and a small flock of birds circling overhead along smooth paths.

Railway Track & Train Kinematics
- Track: Build a closed, smooth `CatmullRomCurve3` loop running across the viaduct, past the straight station platform, and through the ridge tunnel. Generate gravel ballast, wooden sleepers, and twin steel rails aligned accurately to the curve tangent and world up vector.
- Train Consist: Build a vintage black-and-brass steam locomotive (boiler, smokebox, smokestack, cab, headlamp, cowcatcher, rotating spoked wheels, and crank-pinned connecting rods) pulling 3 maroon passenger carriages with bogies and consistent recessed lit windows (4 windows per side on each coach).
- Arc-Length Motion & Station Stop: Advance the locomotive and every coach using exact arc-length spacing (`getPointAt(u)` / `getTangentAt(u)`) so spacing never stretches or bunches on curves. Once per lap, decelerate smoothly, stop for exactly 6 seconds with the middle coach aligned squarely beside the Autumn Valley station platform, and accelerate smoothly back to cruising speed.
- Steam Behavior: Emit rising, expanding, fading steam puffs from the smokestack that drift slightly backward relative to travel direction; suppress emission and fade active puffs quickly while the smokestack is inside the tunnel volume so steam never clips through the mountain rock.

Atmosphere, Camera & Engineering Constraints
- Use late-afternoon golden-hour lighting with a warm shadow-casting directional sun, cool sky/ground hemisphere fill, gentle valley fog, procedural sky gradient, and lightweight offscreen `<canvas>` albedo/bump textures for stone masonry, wood grain, grass/rock, and water.
- Use `OrbitControls` with damping enabled, drag-to-orbit and scroll-to-zoom, sensible min/max distances, and a polar angle clamp preventing the camera from dipping under the slab.
- Frame the initial hero camera view so the entire diorama slab, all four corners, the peak summits, the viaduct, train, village, castle, and farm are visible with comfortable margin.
- Keep the UI minimal: a quiet title ("Autumn Valley Railway") in one corner and the hint "drag to orbit · scroll to zoom" along the bottom edge.
- Handle window resizing cleanly, clamp `devicePixelRatio` to 2, clamp frame `delta` time so station stops and physics stay stable after tab switches, and output only the complete, runnable `index.html` with no placeholders or TODOs.