# FSPA — Forensic Splatter Pattern Analyzer

Analyze bloodstain/splatter patterns from images to determine impact conditions, predict patterns from droplet parameters, and reconstruct crime scenes in 3D.

---

## Setup

```bash
pip install -r requirements.txt
```

All configuration lives in a single file: **`config.yaml`**

---

## Usage

```bash
python app.py
```

The program reads `config.yaml` to determine which mode to run and what parameters to use.

---

## Modes

### 1. Analyze — Splatter Image → Conditions

Set `mode: analyze` in `config.yaml`.

From a single splatter image, extracts:
- Impact angle (°)
- Impact velocity (m/s)
- Height of fall (m)
- Turbulence index
- Viscosity (Pa·s)
- Probable liquid (blood, water, oil, etc.)
- Number of satellite stains
- Direction vector

**Config to edit:**
```yaml
mode: analyze
input:
  image: inputs/your_splatter.png
```

**Outputs:**
- `outputs/analyzed_<image>.png` — annotated overlay
- `outputs/report.json` — full numerical report

---

### 2. Predict — Droplet Params → Pattern

Set `mode: predict` in `config.yaml`.

Given droplet properties, predicts what splatter pattern it would produce:
- Expected stain width / length (mm)
- Predicted impact angle
- Weber & Reynolds numbers
- Edge morphology (smooth / scalloped / distorted)
- Turbulence level
- Estimated satellite stain count

**Config to edit:**
```yaml
mode: predict
prediction:
  droplet_volume: 0.05       # mL
  droplet_velocity: 5.0      # m/s
  impact_angle: 45           # degrees
  impact_surface: drywall
  liquid_type: blood
```

**Outputs:**
- `outputs/prediction_report.json`

---

### 3. Reconstruct — Scene Images → 3D Origin

Set `mode: reconstruct` in `config.yaml`.

Analyzes multiple stains from a scene and reconstructs where they originated in 3D space.

**Config to edit:**
```yaml
mode: reconstruct
input:
  scene_images:
    - inputs/stain_01.png
    - inputs/stain_02.png
    - inputs/stain_03.png
```

If `scene_images` is empty, it auto-loads all images from `inputs/`.

**Outputs:**
- `outputs/reconstruction_3d.png` — 3D plot with trajectories
- Console shows estimated origin coordinates

---

## Config Reference

| Section | Key | Description |
|---------|-----|-------------|
| `mode` | | `analyze`, `predict`, or `reconstruct` |
| `input.image` | | Path to single splatter image |
| `input.scene_images` | | List of images for 3D reconstruction |
| `environment.gravity` | | m/s² (default 9.81) |
| `environment.surface_type` | | drywall, glass, wood, concrete, fabric |
| `analysis.compute_*` | | Toggle individual calculations on/off |
| `analysis.preprocessing` | | Blur and adaptive threshold parameters |
| `liquids` | | Database of known liquids with density, viscosity, surface tension |
| `prediction.*` | | Droplet parameters for predict mode |
| `reconstruction.*` | | 3D reconstruction settings |

---

## Adding Liquids

Edit the `liquids` section in `config.yaml`:

```yaml
liquids:
  my_liquid:
    density: 1050          # kg/m³
    viscosity: 0.005       # Pa·s
    surface_tension: 0.045 # N/m
    description: "Custom liquid"
```

The analyzer compares estimated values against this database to identify the probable liquid.

---

## File Structure

```
FSPA/
├── config.yaml       ← All settings
├── app.py            ← Entry point
├── core/             ← Image processing, ellipse fitting, physics
├── analysis/         ← Pattern analysis & droplet prediction
├── viz/              ← 2D overlay & 3D reconstruction plots
├── inputs/           ← Place images here
├── outputs/          ← Results saved here
└── requirements.txt  ← Dependencies
```
