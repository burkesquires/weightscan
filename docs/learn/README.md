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

The [calculator](calculator.jpg) is an original AI-generated illustration. Its display shows the answer to the opening example, 512 × 252. The two orange keys represent the two restored groups of weights. This was the image prompt.

> Draw a completely original editorial poster illustration of a vintage pocket calculator. PORTRAIT 4:5. Straight-on flat orthographic view. Perfectly upright, centered, facing the viewer. No perspective whatsoever. All horizontal edges parallel to the bottom border and all columns vertical. No tilted elements. Give this icon strong graphic charisma like a 1960s Swiss modernist screenprint for a science magazine, crisp geometric silhouettes with subtly speckled printed ink and an understated halftone shadow.
>
> The hero is a single beautiful midnight navy retro calculator with broad rounded corners, a slender deep teal inset border, and a slim cream horizontal accent stripe below the screen. Big wide dark green-black rectangular display showing the exact SIX luminous pale mint seven-segment digits "129024" on ONE horizontal line, correct and readable. Below it an absolutely regular keypad matrix of exactly SIXTEEN square keys with small rounded corners, FOUR columns by FOUR rows. All 16 keys flush in the same plane, identical in size and shape, equal empty gaps, never floating. Key surfaces are blank, just solid color. Fourteen keys are warm ivory and EXACTLY TWO keys are vivid red-orange, one at row two column three, one at row three column two. No holes, no exploded parts. The neat grid of solid keys echoes a matrix of model weights. A few tiny geometric halftone squares in dark teal sit on the mint field to the right and left of the device as subtle decoration. No other text apart from 129024, no numbers or symbols on keys, no logos, no labels, no wires or people. The complete calculator silhouette occupies 72 percent of the canvas width and about 78 percent of the height. Generous even mint green margin around all sides, edges of canvas a uniform flat seafoam mint color (#80ebc0). Balanced vertical symmetry. Limited palette of dark ink navy, sea green, mint green, warm cream, orange vermilion. A bold clean inviting print, never photographic, no 3D perspective.

</details>
