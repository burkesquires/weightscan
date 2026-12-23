# Why did the answer change?

[Open the guide](https://burkesquires.github.io/weightscan/) · [Download the square PDF](https://burkesquires.github.io/weightscan/weightscan.pdf)

Use the arrows, swipe or choose a topic. **Copy link** shares the current page. The [two-gate experiment](https://burkesquires.github.io/weightscan/#gates) and the [28-block map](https://burkesquires.github.io/weightscan/#map) use recorded results. Readers can explore them without installing Weightscan or downloading a model.

For a social post, share the guide link or upload the PDF as a document. The PDF replaces interactive controls with tables and includes links back to the guide. An uploaded PDF stays at that edition. The web link follows the latest published version.

## Keeping the lesson current

The [workflow](../../.github/workflows/ci.yml) rebuilds the guide, preview image and PDF on each push to `main`. GitHub Pages receives only `build/guide` after the browser checks and package tests pass. Pull requests run the checks without publishing.

1. Check in the study records, analysis and [verified summary](../pilot/difficulty/summary.json) together. The [builder](../../tools/build_guide.py) recomputes the results and checks the relationships behind the examples. A mismatch stops the release.
2. For a new experiment or a changed conclusion, update the builder's evidence checks, the explanation in [index.html](index.html) and any interactive displays in [guide.js](guide.js). Existing scores come from the reports. New topics need an author.
3. Keep existing section IDs so shared links still work. Give each new section a chapter label, a source link and a readable print version. Review [style.css](style.css) and extend the [browser checks](../../tools/render_guide.cjs) for new controls.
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

## Artwork and colors

Burke Squires created the [Weightscan artwork](weightscan.jpg) in Gemini. The README and guide use the same 16:9 original. Keep the left side below the wordmark clear for the desktop title. The phone layout and the square PDF place their titles below the complete image. The social preview uses the artwork alone.

[The shared palette](../../tools/visual_theme.py) supplies the guide, PDF and research charts. Cyan draws attention to the main result and violet distinguishes comparison groups. Gold highlights a selected weight or a lost answer. Keep the labels and signed values visible when changing colors.

To redraw the six research figures from the saved reports, install Matplotlib and run these commands from the repository root.

```sh
python tools/plot_sensitivity.py docs/pilot/sensitivity/map.json docs/pilot/sensitivity/map.png
python tools/plot_sensitivity.py docs/pilot/interaction/interaction.json docs/pilot/interaction/interaction.png
python tools/plot_sensitivity.py docs/pilot/replication docs/pilot/replication/comparison.png
python tools/plot_transfer.py docs/pilot/transfer/transfer.png
python tools/plot_difficulty.py docs/pilot/difficulty
```
