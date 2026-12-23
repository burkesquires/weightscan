# Why did the answer change?

[Open the guide](https://burkesquires.github.io/weightscan/) · [Download the square PDF](https://burkesquires.github.io/weightscan/weightscan.pdf)

Use the arrows, swipe or choose a topic. **Copy link** shares the current page. The [two-gate experiment](https://burkesquires.github.io/weightscan/#gates) and the [28-block map](https://burkesquires.github.io/weightscan/#map) use recorded results. Readers can explore them without installing Weightscan or downloading a model.

For a social post, share the guide link or upload the PDF as a document. The PDF replaces interactive controls with tables and includes links back to the guide. An uploaded PDF stays at that edition. The web link follows the latest published version.

## Keeping the lesson current

The [workflow](../../.github/workflows/ci.yml) rebuilds the guide, preview image and PDF on each push to `main`. GitHub Pages receives only `build/guide` after the browser checks and package tests pass. Pull requests run the checks without publishing.

1. Check in the study records, analysis and [verified summary](../pilot/difficulty/summary.json) together. The [builder](../../tools/build_guide.py) recomputes the results and checks the relationships behind the examples. A mismatch stops the release.
2. For a new experiment or a changed conclusion, update the builder's evidence checks, the explanation in [index.html](index.html) and any interactive displays in [guide.js](guide.js). Existing scores come from the reports. New topics need an author.
3. Keep existing section IDs so shared links still work. Give each new section a source link and a readable print version. Review [style.css](style.css) and extend the [browser checks](../../tools/render_guide.cjs) for new controls.
4. Preview the web and PDF versions before merging. Generated files stay in the ignored build directory.

## Local preview

Run from the repository root with Python, Node.js 24 and npm. These commands keep the browser tools inside `build`.

```sh
python -m pip install .
python tools/build_guide.py
npm install --prefix build --no-save --no-package-lock --ignore-scripts playwright@1.62.1
build/node_modules/.bin/playwright install --only-shell chromium
NODE_PATH="$PWD/build/node_modules" node tools/render_guide.cjs
python -m http.server 8000 --bind 127.0.0.1 --directory build/guide
```

Visit [the local preview](http://127.0.0.1:8000/). To use an installed Chrome instead, skip the browser download and set `CHROME_PATH` to its executable. Set `GUIDE_SCREENSHOTS` to a folder to save desktop and mobile views. Set `GUIDE_URL` to the live URL to check the published interactions without writing a new PDF.

<details>
<summary>Cover illustration</summary>

The [calculator](calculator.jpg) is an original AI-generated illustration. The two raised keys represent two restored groups of weights. This was the image prompt.

> Create a single portrait editorial illustration for a modern science magazine explainer about how altering a handful of numerical weights in a compressed AI model can change a math answer. An oversized, extremely tactile small retro teal pocket calculator is seen in an isometric three-quarter view, rotated a little counterclockwise. Its blank glossy dark display is horizontal. The face consists of an orderly grid of small square raised unlabelled, off-white keycaps. TWO bright vermilion-orange keycaps are hovering a small distance out of their sockets like an exploded diagram, their empty seats clearly visible, no labels. Part of the lower edge breaks into a regular field of tiny ordered teal pixel blocks evoking a numerical matrix. Color and form tell the story. Confident graphic screen-print art, crisp vector-like geometry, inky deep navy shadows, tactile very fine print grain and subtle midcentury halftone shading, bold warm cream and sea green palette, full bleed solid mint background. Clean minimal composition, object centered with enough margin all around for a crop to square. No numbers, no writing, no letters, no text or logo anywhere. No frames, borders, badges, people, robots, hands, graphs or other objects. Crop 4:5 vertical.

</details>
