# Step 3 grid alignment (plume offset of LGCNN 5080)

Until 2026-12-30 the 5080 plumes lay 2 cells (10 m) too far to the right and 2 cells too far
downstream, while the pump cells were in the right place.

**Cause.** The Step 3 U-Net (depth 4, kernel 4, unpadded) halves its input four times. Step 1
turns the 576 x 544 input into 388 x 356 cells, which leaves a remainder of 4 modulo 16. Max
pooling drops remainder rows and columns at the lower right, but the network crops its skip
connections and its output centrally. The upsampled path (plume body) therefore moves by
2 cells against the first skip connection (pump cells). The training patches (`len_box` 256)
have no remainder. release25 has the same offset on its native grid: 2560 cells give 2372
after Step 1, again 4 modulo 16.

**Fix.** `Release25RuntimeAdapter` traces the streamlines on the full Step 1 grid and then
crops the Step 3 input centrally to a multiple of 2^depth (384 x 352). Output shape and origin
(166, 166) stay the same. `align_step3_grid=False` reproduces release25.

**Check on five 250 m fields against PFLOTRAN** (80 x 64 pump window, relative L2 error of the
warming). The Darcy velocity comes from a steady finite-volume solution of the same pressure
problem. On domain-study task 15 it matches the PFLOTRAN velocity (correlation above 0.9999
in both components).

| Field | Before | Fixed | Fixed, Darcy velocity instead of Step 1 |
| --- | ---: | ---: | ---: |
| 0 | 1.23 | 0.93 | 0.29 |
| 1 | 0.54 | 0.30 | 0.42 |
| 2 | 0.84 | 0.59 | 0.37 |
| 3 | 0.89 | 0.96 | 0.39 |
| 4 | 1.08 | 0.91 | 0.32 |
| Mean | 0.92 | 0.74 | 0.36 |

With the Darcy velocity the best-fitting shift against PFLOTRAN is 1 to 3 cells in both
directions before the fix, and zero in four of five fields after it (1 column in field 4).
Most of the remaining error comes from the Step 1 velocity: in four of five fields it
underestimates the mean cross-flow component around the pumps, so the plumes bend too little.
The RMS error of the maximum temperature rises from 0.62 to 0.94 degrees C with the fix.
