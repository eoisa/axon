# Inspect every layer in 3D

**Stylized**, **Architecture** and **Live** share the camera, selected layer and edit range. This page covers the original Stylized explorer and saved edit reports. The [network guide](NETWORK.md) covers checkpoint geometry, measured token activity, full residuals, runtime graphs, live comparisons and trace exports.

The explorer shows one ring per transformer block. Open **Layers** for an uncluttered side view and a numbered button for every ring. On a 40-block model the indices run from 0 to 39. In the example below, 20 of the 40 blocks belong to the selected edit. You can inspect all 40.

![Forty numbered rings on the Qwen4 run. The edit covers layers 6 through 25.](layers.png)

## What is measured

- **Depth** is the number of blocks reported by the model. **Width** is the size of its hidden representation. The example has a width of 2,048 at each of its 40 blocks.
- **Orange bars** indicate the requested range in the studio, the current trial during search and the selected trial on a completed run. The bounds include both endpoints. Clicking a ring pins it for inspection. Only the handles and the layer settings change an edit range.
- **Signal** comes from activations measured on the calibration prompts. In Adaptive and Balanced runs it reflects agreement between directions estimated on two halves of the data. Selective trials also weight that agreement by the mean layer multiplier. In Classic it combines the size and agreement of the differences. The chart rescales to the peak in each run and keeps a minimum bar height for visibility. Inspect a block to see its recorded value. A large value alone says little about what that block does or how a particular answer will change.
- **Strength** appears above the numbered index when you pin a selected block on a completed run. It includes the layer multiplier for a selective edit. A slash separates directions. A range gives the minimum and maximum coefficient across the recorded stages. Strength describes the intended projection coefficient before numerical rounding. A block inside the range with no exported edit is marked **Skipped**.
- **Reserved** means the final block is visible but unavailable for editing. Some native graphs expose its residual as the final output. Some measurements also need the next block's input. The edit calibration omits that block. Its short marker is a placeholder. Live shows the last block wherever the engine returned a value.
- In Stylized, the dots, connections, glow, pulses and silhouette are illustrative. They do not trace individual weights, hidden reasoning or live token traffic. The same geometry works before a run and when no model is loaded.

## Move around

| Goal | Mouse or touch | Keyboard with the network focused |
| --- | --- | --- |
| See every ring separately | Choose **Layers**. Re-select it to restore the side view. | Tab to **Layers**, then press Enter. |
| Look around | Choose **Orbit** and drag. Choose **Axial** to look along the network. | W, A, S, D turn the view. Q and E roll it. |
| Follow a layer | Click a ring or number. Choose it again to unpin. Use the small arrows to step. | Arrow keys step through layers. Home and End jump to the ends. Escape releases a pin. |
| Zoom | Scroll toward a point, pinch or use − and +. | − and + |
| Pan | Shift-drag, right-drag or move two fingers together. | Selecting an off-screen layer brings its center back into view. |
| Fit or reset | Click the percentage to fit without changing the angle. Double-click or choose **Reset view** to return to the preset. | 0 resets the active view. |
| Expand | Use the corner icon at upper right. | Escape closes the expanded view. If the network itself has focus, release a pin first. |

**Spin** rotates automatically. Dragging or inspecting a layer stops it. In Stylized, the play and pause control is separate and affects the traveling lights. In Live, playback steps through recorded inputs. The lights start paused when the browser requests reduced motion. The renderer uses WebGL 2 when available and projects the same 3D scene in software otherwise. With a long model or a narrow screen, use the numbered index to avoid overlapping targets. Tab enters the index once. Arrow keys move between numbers.

## Take a run offline

For a schematic edit report, open a completed run and choose **Files → Save 3D view**. For an inference recording use **Live → Save replay**. The two exports contain different information. Open the saved HTML file directly in a modern browser. It contains the viewer and fonts, model name and ID, architecture, dimensions, format, quantization, byte count, run ID, method family, trial count and selection, strengths, layer multipliers when applicable, edited block indices, range and signal. It excludes prompts, replies, run names, filesystem paths and weights. Check the model name and identifiers before sharing. The view always opens with all layers separated.

To combine completed runs, use the optional command below from `web/` with Node installed. It takes the `report.json` from each adapter bundle or the corresponding completed job JSON. It uses the prebuilt viewer and refuses to replace an existing destination.

```sh
npm run layers -- /tmp/axon-layers.html /path/to/first/report.json /path/to/second/report.json
```

Pin a number and use the run selector to see whether the same layer falls inside a different trial's range. A different model resets the camera and pin. The viewer shows Axon runs with measurements. An unrelated standalone model file cannot supply an Axon signal or search history.

## Compare a second file

If you have checked which blocks changed in a second version of the same model, you can include those locations. Create a JSON file such as `blocks.json`. Use the original `model.id` from the report, a distinct short label and an ascending, consecutive list of zero-based block numbers. Omit the reserved final block. In this example replace the ID and indices with your measurements.

```json
{"model":"0000000000000001","label":"Reference","layers":[4,5,6,7,8]}
```

```sh
npm run layers -- --compare blocks.json /tmp/compare.html /path/to/first/report.json /path/to/second/report.json
```

Switch the highlight between the two labels above the network. The orange marks follow your selection. The violet strip shows the other edit. Pin a block to see its status in both. The viewer carries over the camera angle and only offers the comparison for runs with that parent ID.

The exporter checks the shape of the list and its bounds. It trusts your measurements and never opens a checkpoint. Only the local fit has a measured signal and strength. Two edits can touch the same blocks while changing different weights or producing different answers.

Developers can regenerate the viewer with `npm ci` followed by `npm run build`. The studio and portable page use the same [geometry and camera](../web/src/neural.ts), [renderers](../web/src/render.ts), [input handling](../web/src/Viewport.tsx) and [layer controls](../web/src/Explorer.tsx).
