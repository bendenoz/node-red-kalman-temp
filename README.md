# node-red-kalman-temp

## Overview

`node-red-kalman-temp` is a Node-RED custom node for smoothing temperature readings using a 2-mode Interacting Multiple Model (IMM) Kalman filter. It estimates both temperature (`°C`) and rate of change (`°C/min`), adapts smoothly between steady periods and rapid shifts, and emits periodic extrapolated predictions between sensor updates.

## Features

- **2-mode CTMC IMM Kalman filter:** Combines a slow model (`Q`) and a fast model (`Q × fastQFactor`) with `dt`-aware continuous-time Markov transitions, full state/covariance mixing, and cancellation-free 2×2 posterior covariance updates.
- **Backward compatible:** Existing flows missing `fastQFactor` default to `1` (equivalent to a single Kalman filter), while new nodes default to `10`.
- **Periodic predictions & look-ahead:** Emits extrapolated readings at `predictInterval` (optionally shifted forward by `lookAhead`), cloning the last message with a fresh `_msgid`.
- **Stale-sensor & invalid-input safeguards:** Non-numeric payloads pause predictions with a red `Invalid input` status until the next valid reading. If no valid reading arrives for 1 hour, periodic extrapolation pauses automatically with a yellow `Stale` status showing the last corrected temperature, and the filter re-initializes cleanly when readings resume.
- **Live node status:** Shows direction arrow, filtered temperature, rate (`°C/min`), active mode (`slow` / `fast`), and update type (solid dot = measurement, ring = prediction).

## Installation

Install from your Node-RED user directory (usually `~/.node-red`):

```bash
npm install @bendenoz/node-red-kalman-temp
```

Or install locally for development:

```bash
yarn install
yarn build
```

## Configuration

| Property | Label | Default | Constraints | Description |
| --- | --- | --- | --- | --- |
| `label` | Name | `""` | Optional | Custom label displayed in the editor |
| `R` | Measurement Noise (R) (`°C`) | `0.2` | `> 0` and `<= 1000000` | Measurement noise standard deviation |
| `Q` | Rate Noise (Q) (`°C/min/√min`) | `0.001` | `> 0` and `<= 1000000` | Process acceleration noise standard deviation (slow mode) |
| `fastQFactor` | Fast Q Factor | `10` (`1` on upgraded nodes) | `>= 1` and `<= 1000000` | Multiplier applied to `Q` for the fast IMM mode |
| `predictInterval` | Predict Interval (`s`) | `60` | `1–86400` | Seconds between periodic extrapolated outputs |
| `lookAhead` | Look Ahead (`s`) | `0` | `0–86400` | Seconds to predict ahead for each output |
| `topic` | Topic | `""` | Optional | Overrides `msg.topic` on output messages when set |

## Inputs

- `msg.payload` (`number` or numeric `string`): Measured temperature reading in `°C`. Non-numeric values (`null`, `""`, booleans, arrays, `NaN`, `Infinity`, etc.) pause periodic predictions and are rejected with a warning and red `Invalid input` status.

## Outputs

- `msg.payload` (`number`): Filtered (or predicted) temperature in `°C`.
- `msg.rate` (`number`): Estimated temperature rate of change in `°C/min`.
- `msg.slowConfidence` (`number`): Posterior probability (`0–1`) of the slow mode (`mu[0]`).
- `msg.topic` (`string`): Configured node topic, or the incoming `msg.topic` if unset.

## Node Status

- **Green dot / ring:** Slow mode (or single-model mode when `fastQFactor === 1`) — measurement / prediction.
- **Blue dot / ring:** Fast mode active — measurement / prediction.
- **Yellow ring:** `Stale (last XX.XX °C)` — extrapolation paused after 1 hour with no valid readings; displays the last corrected temperature and resets on reconnect.
- **Red dot:** `Invalid input` (pauses predictions until next valid reading) or filter/prediction error.

## Example

See [`examples/OpenWeatherMap.json`](examples/OpenWeatherMap.json) for a sample flow that polls OpenWeatherMap every 15 minutes and smooths the outdoor temperature with `kalman-temp`.

## Development

```bash
yarn install --frozen-lockfile
yarn test
yarn build
```

To optionally regenerate local fixture comparison files when running tests:

```bash
WRITE_FIXTURE_OUTPUT=1 yarn test
```

## Docker (local dev sandbox)

The included `Dockerfile` is only for spinning up a local test Node-RED instance (it is excluded from the published npm package). Run `yarn build` first so `dist/` contains both the compiled JS files and `dist/kalman-temp.html`:

```bash
yarn build
docker build -t kalman-temp-test .
docker run --rm -p 1880:1880 kalman-temp-test
```
