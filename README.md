# pet_stmod

Spatiotemporal-mapping PET toy simulator (forward/inverse), built incrementally for thesis Chapter 4.

The implementation is structured so that we can extend seamlessly from:
- 1 decay event -> many decay events, and
- 1 noise realization (MC=1) -> many noise realizations (MC=N).

## Setup

```bash
python -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

## Figures

All generated figures are saved into `outputs/`.

## Step scripts

### (1) Ring, r_emit, LOR, and (l,t) hits

```bash
python scripts/step1_geometry_fig.py
```

This project reads key numeric values from environment variables so you can keep them consistent with thesis v05 Section 4.5.

Required:

- `RING_RADIUS_M`: ring radius R [m]
- `L_PRE_M`: pre-chirp length L_pre [m]

Example (PowerShell):

```powershell
$env:RING_RADIUS_M = "0.4"
$env:L_PRE_M = "..."   # fill from v05 4.5
python .\scripts\step1_geometry_fig.py
```

### (2) z-t diagram: modulation window and carrier pulse

```bash
python scripts/step2_zt_fig.py
```

Additional required (for now):

- `PULSE_WIDTH_LPRE_S`: pulse width at z=L_pre, Δt_p(L_pre) [s]

Optional (for wedge-shaped band using β2 and spectral width):

- `BETA2_S2_M`: β2 [s^2/m]
- `DOMEGA_RAD_S`: Δω [rad/s]

Optional modulation point:

- `Z_MOD_M`: modulation z position [m] (default: L_pre + L_mod/2)
- `T_MOD_S`: modulation start time [s] (default: Δt_PD/2)
