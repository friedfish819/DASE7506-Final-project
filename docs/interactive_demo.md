# Interactive Local Demo

The public `index.html` at the repository root remains a static, no-backend
showcase. A separate interactive page runs the real frozen models through a
local Python HTTP server.

## Start

```bash
python scripts/run_demo_server.py --port 8000
```

Open:

```text
http://127.0.0.1:8000/
```

The static dashboard remains available at:

```text
http://127.0.0.1:8000/index.html
```

## What the page supports

The user can edit a controlled scene description or load one of three examples.
The backend parses the description into the shared constraints format, then runs
the generator, verifier, learned revision policy, and controller.

The browser displays:

- normalized instruction and parsed constraints;
- initial SVG;
- visual-verifier probabilities for each round;
- learned edit action and predicted gain;
- all intermediate SVGs;
- final SVG;
- deterministic final audit and runtime;
- downloadable complete JSON trace.

## Supported prompt subset

This is a controlled scene language, not open-domain image generation.

```text
Draw exactly 2 objects on a nine by nine grid.
Object 1 is a red circle at x 2, y 4, size 1.
Object 2 is a blue square at x 7, y 4, size 1.
Object 1 is left of object 2.
Draw a yellow arrow from object 1 to object 2.
```

Supported:

- 1–4 objects;
- circle, square, triangle, star;
- red, blue, green, yellow;
- x and y in 0–8;
- size 1–3;
- left/right/above/below/near;
- arrow/line connections.

The current interactive checkpoint was trained with zero to two connections.
The server rejects longer requests before inference and returns a structured
`400` explanation.

`size` is a relative small/medium/large scale within the object's grid
location. In the SVG preview, diameters are about one third, two thirds, and
one full grid cell for sizes 1, 2, and 3. It is not the number of grid cells
spanned by the object.

The frozen training data used only sizes 1 and 2. To keep this three-level
interactive control faithful to an explicit prompt, the local demo locks the
decoder's size field to the parsed value. This prompt-locking path is not used
by the reported benchmark evaluations.

Unsupported prompts receive a structured explanation and format hint instead of
silently generating an unrelated image.

## API

```text
GET  /api/health
GET  /api/examples
POST /api/parse
POST /api/run
```

The server binds only to `127.0.0.1`, limits request size, serializes model
inference, executes no arbitrary code, and performs no network access during
generation.

## Verification

```bash
python scripts/check_interactive_demo.py
```

This starts an isolated local server, calls the HTTP API, verifies that the
selected example produces a valid initial and final SVG, and then shuts down the
server.
