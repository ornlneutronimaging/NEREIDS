# Ta foil acceptance specification

The removed placeholder imports an API that does not exist. These reference
values remain acceptance requirements. They have not been validated here.

IPTS-37432, Ta, 0.127 mm foil. Calibration runs 19383 / 19385 at 301.79 K.
The absolute temperature residual must be at most 10 K.

| Setpoint | Sample | Open beam | Frame mean (K) |
|---|---:|---:|---:|
| 100 C | 19387 | 19388 | 389.85 |
| 200 C | 19389 | 19390 | 502.06 |
| 300 C | 19391 | 19392 | 606.26 |
| 400 C | 19393 | 19394 | 708.30 |
| 600 C | 19395 | 19396 | 901.67 |
| 800 C | 19397 | 19398 | 1093.0 |

The 800 C mean excludes the floating left thermocouple. A runnable test
requires the private raw runs and a verified adapter to the counts API.
