#!/usr/bin/env python3
"""Breakout radar: rank under-visited games by their chance of reaching
100,000 visits within the next 30 days.

Approach (deterministic, standard library only):

1.  Summarise the snapshot's background growth ("drift") from established
    games: the median log-growth slope and its 90th percentile.
2.  Classify the snapshot into one of four "week kinds" (nothing / quiet /
    normal / viral) with a Gaussian posterior over (drift, q90).  Each kind
    has a fixed centre drift used for scoring.
3.  Score every eligible game (visits < 25,000) twice at each kind centre:
      - a mechanistic model: log-linear trend with precision-weighted
        shrinkage toward the drift prior, a growth-duration mixture, a
        lognormal observation noise term, spike caps and a late-rise term;
      - a gradient-boosted tree ensemble (120 depth-3 trees) over 33
        hand-built features of the visit history.
    The two probabilities are blended in logit space
    (0.55 GBM / 0.45 mechanistic, temperature 1.2) and averaged over the
    kind posterior.
4.  Choose the list length (0..10) that maximises the expected points
    under the scoring rule, integrating over the Poisson-binomial
    distribution of the other games' breakouts conditioned on each kind's
    plausible total breakout count.

Input contract: snapshot JSON files (`*.in`) in $MAKEFUN_INPUT_DIR
(default /input); answers are written as `<id>.out` containing
{"ranked": [...]} in $MAKEFUN_OUTPUT_DIR (default /output).  With two
command-line arguments, argv[1] is the input file and argv[2] the output
file (used when no input directory files are present).
"""

import json
import math
import os
import statistics
import sys

# --------------------------------------------------------------------------
# Fitted constants (offline fitting on the 12 practice snapshots).
# --------------------------------------------------------------------------

# Mechanistic model parameters (38 values, fitted by coordinate search on
# leave-one-snapshot-out expected points).
MECH = [
    2.4, -0.6, -1.4, -2.9, -2.3, 0.0, -0.4, 0.11, 0.016, 0.05,
    0.42, 0.42, 1.1, 0.04, 0.05, 0.147, 1.14, 0.1, -0.94, 0.7,
    1.46, 0.0, -0.55, 2.06, -1.47, -3.0, -0.37, -6.0, 0.03, 0.02,
    0.3, 0.17, -1.6, -1.2039728043259361, -1.2039728043259361, 0.0,
    -3.912023005428146, -5.298317366548037,
]

# Week kinds: (name, min breakouts, max breakouts, prior weight).
KINDS = [
    ("nothing", 0, 0, 2.0 / 17.0),
    ("quiet", 2, 4, 6.0 / 17.0),
    ("normal", 4, 8, 3.0 / 17.0),
    ("viral", 11, 18, 6.0 / 17.0),
]

# Scoring drift centre per kind (median drift of that kind's snapshots).
CENTRE = {
    "nothing": -0.0201,
    "quiet": -0.0073,
    "normal": 0.0039,
    "viral": 0.0297,
}

# Gaussian parameters per kind over (drift, q90):
# (mean_drift, sd_drift, mean_q90, sd_q90), fitted on practice snapshots.
KIND_GAUSS = {
    "nothing": (-0.02011441933444506, 0.0025, 0.05927682030172527, 0.01762079791495343),
    "quiet": (-0.004729785651859805, 0.004912202789850354, 0.10349657942792422, 0.019377160576864658),
    "normal": (0.004481848679215443, 0.0025, 0.12578227362643368, 0.015),
    "viral": (0.02964655239796064, 0.0025, 0.16930671303887398, 0.015),
}

# Gradient-boosted ensemble: intercept, learning rate, 120 trees.
# Tree encoding: leaf = float; split = [feature, threshold, left, right]
# (left when feature value <= threshold).
GBM_INIT = -3.5022840716414
GBM_LR = 0.06

TREES = [
[17, -0.9337, [28, 0.44, [26, 0.02846, -0.8911, -0.001407], [16, -1.476, -0.3282, 2.176]], [4, 7.487, [21, 1.0, 2.496, -0.6917], [3, 0.01, 1.522, 11.95]]],
[17, -0.9337, [14, 1.767, [20, 0.3742, 1.495, -0.7621], [26, 0.005718, -0.9771, -0.3056]], [30, 0.0642, [18, -0.7686, -0.3929, 1.63], [23, 0.2239, 8.912, 1.141]]],
[17, -0.9337, [17, -1.635, [26, 0.005718, -0.9475, -0.3339], [15, 0.0228, 2.075, -0.3125]], [16, 0.6729, [26, 0.002813, -0.7098, 1.601], [12, 3.822, 1.725, 5.844]]],
[17, -0.9337, [28, 0.44, [26, 0.02846, -0.8672, 0.02246], [31, 0.0007474, -0.5567, 1.562]], [22, 0.7989, -0.4464, [30, 0.03635, -0.01509, 4.248]]],
[17, -0.9337, [19, -1.767, [26, 0.005718, -0.9649, -0.2656], [22, 0.6774, -0.7408, 1.403]], [17, -0.1054, [12, 5.731, -0.4501, 2.117], 3.787]],
[17, -0.9337, [28, 0.44, [26, 0.02846, -0.8501, 0.03187], [31, 0.009122, -0.3982, 1.605]], [26, 0.002813, [25, 0.161, -0.7699, 1.165], [22, 0.8512, -0.3171, 3.28]]],
[18, -1.908, [12, 7.372, [26, 0.02846, -0.9572, -0.2949], [26, 0.003246, -0.7165, 0.9497]], [22, 0.6598, -0.8146, [26, -0.007268, 0.005339, 2.25]]],
[18, -1.908, [12, 7.372, [26, 0.02846, -0.9524, -0.2852], [26, 0.003246, -0.7049, 0.8728]], [22, 0.6598, -0.8055, [18, -0.8171, 0.7354, 2.499]]],
[18, -1.908, [12, 7.372, [23, 0.1242, -0.274, -0.9481], [26, 0.003246, -0.6932, 0.8038]], [22, 0.6598, -0.7964, [12, 4.128, 0.2648, 1.914]]],
[17, -1.709, [12, 7.434, [26, 0.02846, -0.981, 0.05021], [26, 0.003246, -0.6886, 0.8006]], [22, 0.6713, -0.7992, [3, 0.01, -0.1179, 1.669]]],
[18, -1.908, [12, 7.372, [23, 0.1242, -0.2374, -0.9386], [26, 0.003246, -0.6693, 0.6851]], [26, -0.01883, -0.8155, [23, 0.3, 1.407, -0.7349]]],
[17, -1.709, [26, 0.005718, [12, 7.572, -0.9654, -0.5339], [18, -3.676, -0.8414, 0.4908]], [17, -0.5122, [15, 0.0243, 1.209, -0.4221], [27, 0.1301, -0.5508, 1.872]]],
[18, -1.908, [12, 7.372, [23, 0.1242, -0.207, -0.9293], [26, 0.003246, -0.6473, 0.6425]], [26, -0.01883, -0.8089, [23, 0.3, 1.174, -0.7276]]],
[17, -1.709, [26, 0.005718, [12, 7.572, -0.9585, -0.5094], [14, 3.815, 0.4799, -0.8283]], [17, -0.5122, [15, 0.0243, 1.037, -0.4251], [27, 0.1301, -0.5594, 1.58]]],
[18, -1.908, [12, 7.372, [26, 0.0283, -0.9601, -0.3489], [20, 0.3185, 0.8157, -0.535]], [26, -0.01883, -0.8019, [12, 4.03, 0.0122, 1.192]]],
[0, 6.103, [26, 0.003246, [20, 1.014, -0.9621, -0.3905], [13, 14.5, -0.8062, 0.6617]], [16, 0.6672, [15, 0.03348, 0.9227, -0.2878], [15, 0.05556, 0.6672, 1.729]]],
[17, -1.709, [26, 0.005718, [12, 7.572, -0.9476, -0.4771], [18, -3.676, -0.8147, 0.4764]], [22, 0.6713, -0.7926, [3, 0.01, -0.3086, 1.041]]],
[0, 6.103, [26, 0.003246, [20, 1.014, -0.9548, -0.3716], [13, 14.5, -0.7946, 0.6075]], [26, -0.01883, -0.7961, [17, -0.2447, 0.2444, 1.429]]],
[17, -1.709, [12, 7.434, [26, 0.02846, -0.9565, 0.1963], [0, 5.186, -0.4965, 0.801]], [12, 3.285, [17, -1.233, 0.3321, -0.5565], [18, -1.504, -0.6427, 1.005]]],
[17, -1.709, [26, 0.005718, [12, 7.572, -0.9355, -0.4446], [1, 4.219, -0.8004, 0.4733]], [22, 0.6713, -0.7917, [3, 0.01, -0.3274, 0.8717]]],
[1, 5.215, [29, 1.43, [1, 5.004, -0.9402, -0.2405], [9, 4.505, 0.9203, -0.7289]], [26, 0.005718, [0, 6.31, -0.7007, 0.1859], [13, 15.26, 0.1137, 1.583]]],
[1, 5.215, [29, 1.43, [1, 5.004, -0.9356, -0.2337], [18, -4.004, -0.7201, 0.8759]], [22, 0.5822, -0.8471, [13, 12.9, -0.1184, 0.8939]]],
[0, 6.103, [26, 0.003246, [20, 1.014, -0.9398, -0.3185], [13, 14.5, -0.7633, 0.5643]], [26, -0.01883, -0.7991, [17, -0.2447, 0.1283, 1.174]]],
[1, 5.215, [29, 1.43, [1, 5.004, -0.9279, -0.2122], [9, 4.505, 0.8913, -0.7126]], [22, 0.5822, -0.839, [12, 3.303, -0.4268, 0.678]]],
[1, 5.215, [29, 1.43, [1, 5.004, -0.9229, -0.2061], [19, -3.933, -0.7042, 0.8541]], [26, -0.003668, [0, 6.511, -0.8582, -0.01205], [13, 17.6, 0.1414, 1.131]]],
[22, 0.6261, [29, 1.613, -0.9225, [15, 0.04561, 0.3216, -0.3669]], [14, 3.632, [26, 0.002813, -0.2469, 0.6694], -0.8632]],
[22, 0.6261, [29, 1.613, -0.917, [30, -0.007214, 0.3153, -0.3627]], [19, -3.632, -0.8561, [26, -0.01883, -0.8189, 0.4892]]],
[22, 0.6261, [20, 0.3249, [9, 4.06, -0.3988, 0.4276], -0.9115], [1, 4.522, -0.8487, [3, 0.01, -0.4124, 0.5322]]],
[22, 0.6261, [29, 1.613, -0.906, [25, -0.05436, -0.3531, 0.3357]], [19, -3.632, -0.8422, [13, 12.8, -0.1962, 0.6185]]],
[26, -0.003668, [19, -1.393, [3, 0.06203, -0.919, -0.1957], [26, -0.01883, -0.704, 0.4308]], [0, 6.672, [12, 7.425, -0.37, 0.5175], [22, 0.8624, -0.728, 1.046]]],
[22, 0.6261, [20, 0.3249, [9, 4.06, -0.3759, 0.4456], -0.8975], [19, -3.632, -0.8315, [3, 0.01, -0.4207, 0.4687]]],
[12, 5.577, [27, 0.1437, [23, 0.1734, -0.9242, -0.4673], [1, 6.36, -0.5156, 0.7668]], [26, 0.005718, [24, -1.154, 0.7622, -0.506], [7, 0.005989, 1.247, 0.09088]]],
[26, -0.003668, [14, 1.393, [3, 0.01793, 0.4049, -0.6932], [3, 0.06203, -0.9073, -0.1857]], [9, 4.639, [2, -0.01665, -0.6397, 0.4679], -0.7965]],
[12, 4.692, [24, -0.1542, [18, -0.7521, -0.535, 0.4145], -0.9043], [26, -0.01883, -0.8019, [9, 4.661, 0.5421, -0.7557]]],
[22, 0.6261, [29, 1.613, -0.8841, [25, -0.05436, -0.3204, 0.3922]], [1, 4.522, -0.8123, [3, 0.01, -0.4249, 0.4169]]],
[12, 4.692, [24, -0.1542, [18, -0.7521, -0.5209, 0.383], -0.8967], [26, -0.01883, -0.7912, [9, 4.661, 0.4979, -0.7405]]],
[22, 0.6261, [20, 0.3249, [9, 4.06, -0.3502, 0.5057], -0.8758], [14, 3.632, [3, 0.01106, -0.2962, 0.4347], -0.8007]],
[12, 5.577, [27, 0.1437, [23, 0.1734, -0.9132, -0.4195], [1, 6.36, -0.4996, 0.6631]], [26, 0.005718, [24, -1.154, 0.6556, -0.4882], [7, 0.005989, 1.081, 0.02188]]],
[26, -0.003668, [14, 1.393, [3, 0.01793, 0.3754, -0.6681], [3, 0.06203, -0.8878, -0.1577]], [0, 6.672, [29, 0.622, -0.2894, 0.8456], [22, 0.8624, -0.7202, 0.8231]]],
[12, 4.692, [24, -0.1542, [4, 1.248, 0.9663, -0.333], -0.8836], [25, -0.09744, -0.7719, [3, 0.01038, -0.3374, 0.5392]]],
[26, -0.01883, -0.8528, [13, 17.0, [19, -1.394, -0.5036, 0.3114], [3, 0.01102, -0.1941, 0.874]]],
[22, 0.6261, [20, 0.3249, [9, 4.06, -0.3323, 0.5241], -0.8601], [14, 3.632, [3, 0.01106, -0.2762, 0.3885], -0.7876]],
[26, 0.005718, [1, 6.127, [7, -0.3426, -0.0847, -0.9003], [26, -0.01883, -0.7243, 0.1437]], [13, 17.03, [17, -0.4188, -0.5248, 0.4042], [23, 0.1575, -0.2788, 1.132]]],
[12, 4.692, [24, -0.1542, [4, 1.248, 0.9532, -0.3206], -0.8716], [9, 4.632, [26, -0.01883, -0.7163, 0.4053], -0.7538]],
[22, 0.6261, [20, 0.3249, [9, 4.06, -0.324, 0.5354], -0.8483], [19, -3.632, -0.7723, [29, 0.558, 0.06467, 1.072]]],
[26, -0.01883, -0.8292, [9, 4.654, [29, 0.384, 0.04162, 1.042], -0.7868]],
[26, 0.005718, [1, 6.127, [7, -0.3426, -0.05526, -0.8904], [23, 0.2274, 0.2232, -0.4666]], [18, -0.8761, [4, 1.891, 0.6712, -0.5418], 0.7157]],
[12, 4.692, [24, -0.1542, [4, 1.248, 0.9015, -0.3087], -0.8613], [25, -0.09744, -0.7449, [3, 0.01038, -0.3154, 0.4572]]],
[26, -0.01883, -0.8165, [13, 17.0, [19, -1.394, -0.47, 0.2462], [3, 0.01102, -0.1999, 0.7455]]],
[22, 0.6261, [29, 1.613, -0.8338, [30, -0.007214, 0.4586, -0.2703]], [12, 2.636, [23, 0.1897, -0.8646, -0.06202], [3, 0.01021, -0.4161, 0.3511]]],
[9, 4.633, [31, -0.0114, [31, -0.1221, 0.4249, -0.8372], [29, 0.66, 0.03714, 1.172]], -0.8019],
[26, -0.01883, -0.8053, [13, 17.0, [14, 1.394, 0.229, -0.4523], [31, -0.009679, -0.6819, 0.5244]]],
[26, 0.005718, [1, 6.127, [7, -0.3426, -0.02752, -0.8767], [9, 3.109, -0.2752, 0.3976]], [18, -0.8761, [4, 1.891, 0.6313, -0.5308], 0.6476]],
[9, 4.633, [3, 0.01093, [7, 0.1269, -0.6535, 0.3934], [13, 16.8, -0.07465, 0.6954]], -0.7895],
[26, -0.01883, -0.7924, [12, 2.636, [8, 10.0, -0.03156, -0.7372], [14, 1.402, 0.5298, -0.06978]]],
[22, 0.6261, [20, 0.3249, [9, 4.06, -0.2915, 0.5808], -0.8173], [19, -3.632, -0.7429, [12, 2.652, -0.496, 0.2449]]],
[26, 0.005718, [1, 6.127, [7, -0.3426, -0.006446, -0.8649], [9, 3.109, -0.2798, 0.3737]], [13, 17.03, [16, 1.174, -0.4797, 0.361], [25, 0.1438, 1.104, -0.03746]]],
[26, -0.01883, -0.7785, [9, 4.654, [29, 0.384, 0.01657, 0.8333], -0.7435]],
[22, 0.6261, [29, 1.613, -0.8061, [3, 0.01348, 0.4902, -0.247]], [1, 4.522, -0.7281, [17, -0.3351, -0.06083, 0.4663]]],
[26, -0.01883, -0.7676, [12, 2.636, [8, 10.0, -0.01326, -0.7174], [3, 0.0101, -0.4445, 0.2826]]],
[9, 4.633, [3, 0.01093, [7, 0.1269, -0.6378, 0.375], [3, 0.01466, 0.5906, -0.1135]], -0.7577],
[26, 0.005718, [27, 0.1582, [20, 0.3555, -0.02318, -0.8105], [23, 0.1972, 0.8788, -0.5295]], [18, -0.8761, [4, 1.891, 0.5631, -0.522], 0.5774]],
[12, 4.692, [24, -0.1542, [4, 1.248, 0.9573, -0.2752], -0.8344], [6, 0.05847, [3, 0.0109, -0.2466, 0.4174], -0.8027]],
[26, -0.01883, -0.7534, [13, 17.0, [12, 2.754, -0.6646, 0.01028], [31, -0.009679, -0.6767, 0.4511]]],
[9, 4.633, [31, -0.0114, [31, -0.1221, 0.4943, -0.8092], [27, 0.005063, 0.8838, -0.009366]], -0.745],
[26, -0.01883, -0.7416, [9, 4.654, [29, 0.384, 0.001082, 0.7303], -0.7084]],
[6, 0.05378, [2, -0.0118, [30, -0.07651, 0.7204, -0.8667], [2, 0.009419, 0.8578, 0.01262]], [6, 0.06252, 0.1395, -0.8827]],
[26, 0.005718, [1, 6.127, [7, -0.3426, 0.03118, -0.8458], [9, 3.109, -0.2654, 0.3738]], [27, 0.2865, [15, 0.0151, 0.6966, -0.2515], 0.6238]],
[6, 0.05378, [3, 0.01099, [7, 0.1211, -0.5914, 0.3295], [13, 16.8, -0.0854, 0.6697]], [6, 0.06252, 0.135, -0.8708]],
[26, -0.01883, -0.7279, [9, 4.654, [29, 0.384, 0.002137, 0.6747], -0.6953]],
[22, 0.6261, [20, 0.3249, [9, 4.06, -0.2563, 0.5919], -0.7762], [1, 4.522, -0.7081, [17, -0.3351, -0.07244, 0.4512]]],
[26, 0.005718, [1, 6.127, [7, -0.3426, 0.03605, -0.8351], [9, 3.109, -0.257, 0.3556]], [23, 0.1897, [3, 0.01211, 0.2505, -0.6106], [6, 0.05325, 0.7157, -0.5652]]],
[13, 17.1, [19, -1.394, [25, -0.04667, 0.287, -0.5634], [14, 0.8542, -0.6456, 0.3665]], [3, 0.01097, [19, -1.804, -0.8511, 0.2352], [9, 4.263, 0.615, -0.5804]]],
[26, -0.01883, -0.7134, [12, 2.636, [8, 10.0, 0.02592, -0.6723], [3, 0.0101, -0.3912, 0.2288]]],
[6, 0.05378, [2, -0.0118, [30, -0.07651, 0.7035, -0.8503], [2, 0.009419, 0.7798, 0.001219]], [23, 0.2092, 0.1452, -0.8534]],
[21, 9.0, [6, 0.06043, [13, 17.0, -0.09241, 0.3689], -0.846], -0.7052],
[26, 0.005718, [27, 0.1582, [20, 0.3555, 0.002125, -0.7851], [23, 0.1972, 0.7998, -0.5026]], [5, 0.2485, [15, 0.01408, 0.7053, -0.1779], 0.7318]],
[26, -0.01883, -0.6992, [14, 4.074, [6, 0.058, 0.1581, -0.8254], -0.6735]],
[9, 4.633, [29, 0.5, [18, -0.8735, -0.3131, 0.317], [25, 0.0847, 1.15, -0.6638]], -0.689],
[26, -0.01883, -0.6889, [12, 2.636, [8, 10.0, 0.01737, -0.6499], [3, 0.0101, -0.3855, 0.2147]]],
[21, 9.0, [6, 0.06043, [23, 0.1649, -0.2384, 0.2301], -0.8179], -0.6877],
[12, 4.692, [24, -0.1542, [4, 1.248, 0.9736, -0.2375], -0.8132], [25, -0.09744, -0.6747, [30, 0.003305, 0.7677, 0.01492]]],
[26, 0.005718, [1, 6.127, [7, -0.3426, 0.04084, -0.8165], [9, 3.109, -0.2641, 0.3758]], [5, 0.2485, [15, 0.01408, 0.6534, -0.1791], 0.7127]],
[14, 4.089, [6, 0.05791, [3, 0.01094, -0.3244, 0.2406], -0.8037], -0.6758],
[13, 17.1, [24, -1.499, [31, 0.1516, -0.3872, 0.4607], [29, 0.652, -0.5146, 0.3639]], [3, 0.01097, [14, 1.804, 0.2205, -0.8218], [9, 4.263, 0.5266, -0.5423]]],
[26, -0.01883, -0.6743, [13, 6.8, [23, 0.2135, -0.8105, 0.1325], [6, 0.05318, 0.1588, -0.5355]]],
[14, 4.089, [6, 0.05791, [3, 0.01094, -0.3085, 0.2208], -0.7864], -0.6651],
[26, 0.005718, [27, 0.1582, [20, 0.3555, 0.006732, -0.7651], [9, 2.867, -0.4124, 0.8397]], [5, 0.2485, [29, 0.99, -0.1695, 0.7154], 0.6938]],
[21, 9.0, [6, 0.06043, [9, 4.19, 0.134, -0.6501], -0.7675], -0.6508],
[9, 4.633, [29, 0.5, [18, -0.8735, -0.297, 0.2994], [25, 0.0847, 0.9743, -0.6527]], -0.6585],
[26, -0.01883, -0.6593, [2, -0.01386, [30, -0.07475, 0.745, -0.8204], [2, 0.0008779, 0.8507, -0.03992]]],
[13, 19.8, [31, 0.09662, [27, 0.004744, 0.1267, -0.7259], [15, 0.02399, -0.3554, 0.4146]], [13, 29.7, [9, 4.043, 0.6105, -0.5296], [12, 7.2, -0.7465, -0.1975]]],
[12, 4.692, [24, -0.1542, [31, 0.01903, 0.96, -0.2307], -0.7981], [25, -0.09744, -0.6568, [30, 0.003305, 0.6753, 0.01441]]],
[21, 9.0, [6, 0.06043, [9, 4.19, 0.1241, -0.6327], -0.7401], -0.6372],
[26, -0.01883, -0.6468, [12, 2.636, [13, 7.38, -0.6116, 0.06364], [3, 0.0101, -0.345, 0.1813]]],
[14, 4.089, [6, 0.05791, [3, 0.01094, -0.2971, 0.2007], -0.7525], -0.6391],
[20, 0.2746, [15, 0.01898, [12, 3.829, -0.5853, 0.6098], -0.8603], [10, 0.0, [3, 0.01449, 0.2293, -0.5371], [15, 0.006268, -0.3731, 1.004]]],
[26, 0.005718, [1, 6.127, [24, 0.3837, -0.7373, 0.2005], [9, 3.109, -0.2582, 0.3769]], [5, 0.2485, [29, 0.99, -0.1677, 0.6453], 0.6765]],
[13, 17.1, [19, -1.394, [25, -0.04667, 0.395, -0.5296], [14, 0.8542, -0.6522, 0.3479]], [28, 1.787, [13, 24.91, 0.1569, -0.4475], 0.5904]],
[21, 9.0, [6, 0.06043, [9, 4.19, 0.1241, -0.6327], -0.7401], -0.6372],
[26, -0.01883, -0.6342, [2, -0.01386, [30, -0.07475, 0.6703, -0.809], [2, 0.0008779, 0.7548, -0.03909]]],
[20, 0.2746, [15, 0.01898, [12, 3.829, -0.5812, 0.55], -0.8413], [0, 5.609, [29, 0.9, -0.8599, 0.4697], [17, -0.115, -0.05731, 0.7597]]],
[13, 19.8, [31, 0.09662, [30, 0.007436, 0.06802, -0.7649], [15, 0.02399, -0.3383, 0.3678]], [13, 29.7, [9, 4.043, 0.5489, -0.4916], [12, 7.2, -0.7171, -0.1625]]],
[12, 2.63, [27, 0.08531, -0.7738, 0.1387], [3, 0.01015, [23, 0.1326, 0.4245, -0.6002], [9, 4.205, 0.1972, -0.6554]]],
[21, 9.0, [29, 0.988, [16, 0.6545, -0.2847, 0.2194], [21, 1.0, -0.515, 0.8581]], -0.6215],
[12, 2.63, [27, 0.08531, -0.7622, 0.1251], [3, 0.01015, [23, 0.1326, 0.4027, -0.5848], [9, 4.205, 0.188, -0.6452]]],
[26, -0.01883, -0.6154, [12, 2.636, [8, 10.0, 0.09748, -0.6125], [19, -1.402, -0.07151, 0.3165]]],
[13, 17.1, [6, -0.01169, [26, 0.002813, -0.5319, 0.5104], [4, -0.6507, 0.419, -0.4006]], [3, 0.01097, [19, -1.804, -0.799, 0.1765], [31, 0.008162, -0.3048, 0.5319]]],
[25, -0.2007, -0.6076, [6, -0.01544, [26, 0.002813, -0.3062, 0.694], [13, 19.9, -0.2329, 0.1981]]],
[14, 4.089, [6, 0.05791, [3, 0.01094, -0.2895, 0.183], -0.7043], -0.59],
[26, -0.01883, -0.6021, [2, -0.01386, [30, -0.07475, 0.6536, -0.7901], [27, 0.01126, 0.663, -0.05656]]],
[20, 0.2746, [15, 0.01898, [12, 3.829, -0.5615, 0.5176], -0.8148], [10, 0.0, [3, 0.01449, 0.2056, -0.5265], [15, 0.006268, -0.3351, 0.954]]],
[21, 9.0, [29, 0.988, [18, -0.8417, -0.2587, 0.2531], [3, 0.01343, 0.8878, -0.3086]], -0.6008],
[14, 4.089, [6, 0.05791, [3, 0.01094, -0.2895, 0.183], -0.7043], -0.59],
[26, -0.01883, -0.592, [12, 2.636, [8, 10.0, 0.1103, -0.5923], [14, 1.402, 0.2988, -0.06915]]],
[20, 0.2746, [15, 0.01898, [12, 3.829, -0.5544, 0.4912], -0.8037], [10, 0.0, [3, 0.01449, 0.1949, -0.5071], [15, 0.006268, -0.3274, 0.8923]]],
[26, 0.005718, [23, 0.2274, [15, 0.01879, -0.6728, 0.1564], [13, 9.01, 0.3536, -0.7577]], [23, 0.1897, [3, 0.01211, 0.2004, -0.6227], [13, 14.3, -0.1184, 0.731]]],
[21, 9.0, [29, 0.988, [19, -3.052, -0.7586, 0.02463], [21, 1.0, -0.5023, 0.7599]], -0.5881],
[25, -0.2007, -0.5837, [6, -0.01544, [26, 0.002813, -0.3047, 0.6518], [13, 19.9, -0.2238, 0.1865]]],
[26, -0.01883, -0.5774, [14, 4.074, [16, -3.077, 0.6729, -0.01549], -0.5593]],
]

# --------------------------------------------------------------------------
# Small numeric helpers.
# --------------------------------------------------------------------------

def sigmoid(x):
    if x >= 0:
        return 1.0 / (1.0 + math.exp(-x))
    ex = math.exp(x)
    return ex / (1.0 + ex)


def logit(p):
    p = min(max(p, 1e-6), 1.0 - 1e-6)
    return math.log(p / (1.0 - p))


def norm_cdf(x):
    return 0.5 * (1.0 + math.erf(x / math.sqrt(2.0)))


def clip(x, lo, hi):
    return lo if x < lo else hi if x > hi else x


def trend_fit(xs, ys):
    """Least-squares line y ~ x.

    Returns (intercept, slope, slope_se, t_stat, residual_sd).  With fewer
    than three points the residual sd is fixed at 0.3 and the slope se at
    0.01 (a single point gives se 9.0, i.e. no trend information).
    """
    n = len(xs)
    if n == 1:
        return ys[0], 0.0, 9.0, 0.0, 0.3
    mx = sum(xs) / n
    my = sum(ys) / n
    sxx = sum((x - mx) ** 2 for x in xs)
    slope = sum((x - mx) * (y - my) for x, y in zip(xs, ys)) / sxx if sxx > 0 else 0.0
    inter = my - slope * mx
    if n > 2 and sxx > 0:
        ssr = sum((y - (inter + slope * x)) ** 2 for x, y in zip(xs, ys))
        rsd = math.sqrt(ssr / max(n - 2, 1))
        se = max(rsd / math.sqrt(sxx), 0.005)
    else:
        rsd, se = 0.3, 0.01
    return inter, slope, se, slope / se, rsd


def nonzero_days(series):
    """(day_index, visits) pairs for days with positive visits.

    Non-numeric entries are skipped rather than raising: one malformed
    day should not sink the whole snapshot.
    """
    out = []
    for i, v in enumerate(series):
        try:
            fv = float(v)
        except (TypeError, ValueError):
            continue
        if fv > 0:
            out.append((i, fv))
    return out


def last_value(series):
    """Final day's visits as a float; 0.0 when missing or non-numeric."""
    if not series:
        return 0.0
    try:
        return float(series[-1])
    except (TypeError, ValueError):
        return 0.0


def as_float(value, default=0.0):
    try:
        return float(value)
    except (TypeError, ValueError):
        return default


# --------------------------------------------------------------------------
# Snapshot background growth ("drift").
# --------------------------------------------------------------------------

def drift_summary(games):
    """Median and 90th-percentile log-growth slope over established games.

    Established = released at least 14 days ago, at least 1,000 total
    visits, and at least 10 days with nonzero visits.
    """
    slopes = []
    for g in games:
        series = g.get("daily_visits") or []
        if as_float(g.get("days_since_release", 0)) < 14:
            continue
        if as_float(g.get("visits", 0)) < 1000:
            continue
        pts = nonzero_days(series)
        if len(pts) < 10:
            continue
        _, slope, _, _, _ = trend_fit([p[0] for p in pts], [math.log(p[1]) for p in pts])
        slopes.append(slope)
    if not slopes:
        return 0.0, 0.0
    slopes.sort()
    return statistics.median(slopes), slopes[min(len(slopes) - 1, int(0.9 * len(slopes)))]


# --------------------------------------------------------------------------
# Feature vector for the boosted ensemble (33 features).
# --------------------------------------------------------------------------

def future_visits(level, growth, days):
    """Visits over the next 30 days: growth compounds for `days` days and
    then holds (growth >= 0); negative growth decays through all 30 days."""
    if abs(growth) < 1e-9:
        return 30.0 * level
    eg = math.exp(clip(growth, -0.6, 0.6))
    if growth >= 0:
        egd = math.exp(clip(growth * days, -18.0, 18.0))
        return level * eg * (egd - 1.0) / (eg - 1.0) + (30.0 - days) * level * egd
    return level * eg * (math.exp(clip(growth * 30.0, -18.0, 18.0)) - 1.0) / (eg - 1.0)


def quadratic_coef(xs, ys):
    """Quadratic coefficient of the least-squares parabola through the
    points, computed on centred x via the normal equations."""
    n = len(xs)
    mx = sum(xs) / n
    u = [x - mx for x in xs]
    s2 = sum(t * t for t in u)
    s3 = sum(t ** 3 for t in u)
    s4 = sum(t ** 4 for t in u)
    sy = sum(ys)
    suy = sum(t * y for t, y in zip(u, ys))
    suuy = sum(t * t * y for t, y in zip(u, ys))
    den = s4 - s2 * s2 / n - (s3 * s3 / s2 if s2 else 0.0)
    if not den:
        return 0.0
    return (suuy - s2 * sy / n - (s3 * suy / s2 if s2 else 0.0)) / den


def feature_vector(g, drift):
    series = g.get("daily_visits") or []
    n = len(series)
    visits = float(g.get("visits", 0))
    fav_pct = 100.0 * float(g.get("favorites", 0)) / max(visits, 1.0)
    sess = float(g.get("avg_session_min", 0))
    need = max(100000.0 - visits, 1.0)

    pts = nonzero_days(series)
    nz = len(pts)
    if pts:
        xs = [p[0] for p in pts]
        ys = [math.log(p[1]) for p in pts]
        inter, slope, se, tstat, rsd = trend_fit(xs, ys)
        fitted = math.exp(clip(inter + slope * (n - 1), -20.0, 20.0))
        med3 = statistics.median([p[1] for p in pts[-3:]])
        level = math.exp(0.7 * math.log(max(fitted, 1e-9))
                         + 0.3 * math.log(max(med3, 1e-9)))
        last = last_value(series)

        recent = pts[-7:]
        if len(recent) >= 3:
            slope7 = trend_fit([p[0] for p in recent],
                               [math.log(p[1]) for p in recent])[1]
        else:
            slope7 = slope
        curv = quadratic_coef(xs, ys) if nz >= 5 else 0.0

        peak = max(p[1] for p in pts)
        peak_idx = next(p[0] for p in pts if p[1] == peak)
        others = [p[1] for p in pts if p[0] != peak_idx]
        iso = peak / statistics.median(others) if others else 1.0
        post = (pts[-1][1] / peak) if peak_idx < n - 1 else 1.0
        fade = pts[0][1] / max(pts[-1][1], 1.0)
        if nz >= 6:
            recent_ratio = math.log(
                (sum(p[1] for p in pts[-3:]) / 3.0)
                / max(sum(p[1] for p in pts[-6:-3]) / 3.0, 1e-9))
        else:
            recent_ratio = 0.0
        spike_age = float(n - 1 - peak_idx)

        # Precision-weighted shrinkage of the slope toward the drift prior.
        g_shrunk = (slope / (se * se) + drift / 0.0025) / (1.0 / (se * se) + 1.0 / 0.0025)
    else:
        slope = tstat = slope7 = curv = 0.0
        se, rsd = 9.0, 0.3
        level, last = 0.0, 0.0
        iso = post = fade = 1.0
        recent_ratio = 0.0
        spike_age = 0.0
        g_shrunk = drift

    launch = 1.0 if nz <= 4 else 0.0
    young = 1.0 if nz <= 7 else 0.0
    flat = 1.0 if (nz >= 10 and abs(slope) < 0.03) else 0.0
    lev = max(level, 1e-9)

    return [
        math.log(lev + 1.0),                              # log_level
        math.log(last + 1.0),                             # log_last
        slope,                                            # slope
        min(se, 2.0),                                     # se
        clip(tstat, -5.0, 15.0),                          # tstat
        slope7,                                           # slope7
        slope7 - slope,                                   # accel
        clip(curv * 100.0, -5.0, 5.0),                    # curv
        float(nz),                                        # nz
        math.log1p(float(g.get("days_since_release", 1))),  # age_log
        launch,                                           # launch
        young,                                            # young
        fav_pct,                                          # fav_pct
        sess,                                             # sess
        math.log(need / (30.0 * lev)),                    # need_ratio
        visits / 100000.0,                                # visits_frac
        math.log(max(future_visits(lev, g_shrunk, 30), 1e-9) / need),  # proj30
        math.log(max(future_visits(lev, g_shrunk, 10), 1e-9) / need),  # proj10
        math.log(max(future_visits(lev, g_shrunk, 5), 1e-9) / need),   # proj5
        math.log(max(30.0 * lev, 1e-9) / need),           # proj_flat
        math.log(max(iso, 1e-9)),                         # spike_iso
        spike_age,                                        # spike_age
        post,                                             # spike_post
        rsd,                                              # vol
        math.log(max(fade, 1e-9)),                        # fade
        recent_ratio,                                     # recent_ratio
        drift,                                            # drift
        slope * sess / 10.0,                              # slope_x_sess
        launch * sess / 10.0,                             # launch_x_sess
        flat * sess / 10.0,                               # flat_x_sess
        slope * fav_pct / 10.0,                           # slope_x_fav
        g_shrunk,                                         # g_shrunk
        math.log(lev / (need / 30.0)),                    # level_over_need_day
    ]


# --------------------------------------------------------------------------
# Mechanistic breakout model.
# --------------------------------------------------------------------------

DURATIONS = list(range(0, 32, 2))          # growth-duration grid (days)
Z_GRID = [-1.8, -1.0, -0.4, 0.0, 0.4, 1.0, 1.8]
Z_W_RAW = [math.exp(-0.5 * z * z) for z in Z_GRID]
Z_W = [w / sum(Z_W_RAW) for w in Z_W_RAW]


def mech_prepare(g):
    """Per-game quantities the mechanistic model needs (drift-free)."""
    p = MECH
    series = g.get("daily_visits") or []
    n = len(series)
    visits = float(g.get("visits", 0))
    need = max(100000.0 - visits, 1.0)
    fav_pct = 100.0 * float(g.get("favorites", 0)) / max(visits, 1.0)
    sess = float(g.get("avg_session_min", 0))

    pts = nonzero_days(series)
    nz = len(pts)
    rsd0 = math.exp(p[33])
    rsd_floor = math.exp(p[34])
    se_floor = math.exp(p[37])
    if pts:
        xs = [q[0] for q in pts]
        ys = [math.log(q[1]) for q in pts]
        if nz == 1:
            inter, slope, sxx, ssr = ys[0], 0.0, 0.0, 0.0
        else:
            mx = sum(xs) / nz
            my = sum(ys) / nz
            sxx = sum((x - mx) ** 2 for x in xs)
            slope = sum((x - mx) * (y - my) for x, y in zip(xs, ys)) / sxx if sxx > 0 else 0.0
            inter = my - slope * mx
            ssr = sum((y - (inter + slope * x)) ** 2 for x, y in zip(xs, ys)) if nz > 2 else 0.0
        rsd = math.sqrt(ssr / (nz - 2)) if nz > 2 else rsd0
        if rsd < rsd_floor:
            rsd = rsd_floor
        se = max(rsd / math.sqrt(sxx), se_floor) if nz >= 2 else 9.0
        tstat = slope / se if nz >= 2 else 0.0
        fitted = math.exp(clip(inter + slope * (n - 1), -20.0, 20.0))
        med3 = statistics.median([q[1] for q in pts[-3:]])
        peak = max(q[1] for q in pts)
        peak_idx = next(q[0] for q in pts if q[1] == peak)
        others = [q[1] for q in pts if q[0] != peak_idx]
        iso = peak / statistics.median(others) if others else 1.0
        post = (pts[-1][1] / peak) if peak_idx < n - 1 else 1.0
        last = last_value(series)
        peak_age = n - 1 - peak_idx
    else:
        slope, se, tstat = 0.0, 9.0, 0.0
        rsd = max(rsd0, rsd_floor)
        fitted = med3 = last = 0.0
        iso = post = 1.0
        peak_age = n - 1

    if nz >= 3:
        w = sigmoid(p[0])
        level = math.exp(w * math.log(max(fitted, 1e-9))
                         + (1.0 - w) * math.log(max(med3, 1e-9)))
    elif nz == 2:
        level = fitted * 1.5 * sigmoid(p[1])
    else:
        level = fitted * 1.5 * sigmoid(p[2])
    level = max(level, 1e-9)

    launch = 1.0 if nz <= 4 else 0.0
    prior_sd = math.exp(p[4]) if nz <= 4 else math.exp(p[3])
    prec_obs = 1.0 / (se * se)
    prec_prior = 1.0 / (prior_sd * prior_sd)
    g_sd = max(math.sqrt(1.0 / (prec_obs + prec_prior)) * math.exp(p[35]),
               math.exp(p[36]))

    # Isolated-spike cap: a recent lone peak that already faded cannot
    # carry the game to the target on trend alone.
    r = sigmoid(p[22])
    decay_sum = sum(r ** t for t in range(1, 31))
    is_spike = iso >= math.exp(p[20]) and peak_age <= 5 and post < sigmoid(p[21])
    spike_cap = last * decay_sum + level * math.exp(p[23])

    young_mult = sigmoid(p[26]) if (5 <= nz <= 7 and fitted > 800 and slope < 0.05) else 1.0
    sigma = math.exp(p[24]) + math.exp(p[25]) * rsd / math.sqrt(max(nz, 1))
    late_p = sigmoid(p[27] + p[28] * fav_pct + p[29] * sess
                     + p[30] * math.log(level + 1.0))

    return {
        "need": need, "fav_pct": fav_pct, "sess": sess, "slope": slope,
        "tstat": tstat, "level": level, "launch": launch,
        "prec_obs": prec_obs, "prec_prior": prec_prior, "g_sd": g_sd,
        "is_spike": is_spike, "spike_cap": spike_cap,
        "young_mult": young_mult, "sigma": sigma, "late_p": late_p,
    }


def mech_future(level, growth, days):
    """30-day visit total if growth lasts `days` days (then flat)."""
    g = clip(growth, -0.6, 0.8)
    eg = math.exp(g)
    den = eg - 1.0
    if abs(den) < 1e-9:
        den = 1e-9
    if g >= 0:
        egd = math.exp(clip(g * days, -18.0, 18.0))
        return level * eg * (egd - 1.0) / den + (30.0 - days) * level * egd
    return level * eg * (math.exp(clip(g * 30.0, -18.0, 18.0)) - 1.0) / den


def mech_probability(m, drift):
    """Breakout probability from the mechanistic model at a drift value."""
    p = MECH
    g_mean = clip(
        (m["slope"] * m["prec_obs"] + (drift + p[5] * m["launch"]) * m["prec_prior"])
        / (m["prec_obs"] + m["prec_prior"]),
        -0.3, 0.6,
    )
    tstat = m["tstat"]
    gpos = max(g_mean, 0.0) * 10.0
    q = sigmoid(
        p[6] + p[7] * clip(tstat, -5.0, 20.0) + p[8] * m["fav_pct"]
        + p[9] * m["sess"] + p[10] * gpos + p[11] * m["launch"]
    )
    mu = (
        p[12] + p[13] * m["fav_pct"] + p[14] * m["sess"]
        + p[15] * math.log1p(max(tstat, 0.0)) + p[16] * drift * 10.0 + p[17] * gpos
    )
    # Duration weights: lognormal (sustained growth) mixed with a decaying
    # exponential (growth fades quickly), mixed by q.
    sd_dur = math.exp(p[18])
    w_logn = []
    w_exp = []
    for d in DURATIONS:
        lx = math.log(max(d, 0.5))
        w_logn.append(math.exp(-((lx - mu) ** 2) / (2 * sd_dur * sd_dur)) / (max(d, 0.5) * sd_dur))
        w_exp.append(math.exp(-d / math.exp(p[19])))
    s_logn = sum(w_logn)
    s_exp = sum(w_exp)
    dur_w = [q * a / s_logn + (1 - q) * b / s_exp for a, b in zip(w_logn, w_exp)]
    cum = 0.0
    d_med = DURATIONS[-1]
    for d, w in zip(DURATIONS, dur_w):
        cum += w
        if cum >= 0.5:
            d_med = d
            break

    w_sum = sum(dur_w)
    prob = 0.0
    for z, wz in zip(Z_GRID, Z_W):
        gg = g_mean + m["g_sd"] * z
        if gg < 0.0:
            # Negative growth ignores the duration grid entirely.
            f = mech_future(m["level"], gg, 0.0)
            if m["is_spike"]:
                f = min(f, m["spike_cap"])
            f *= m["young_mult"]
            prob += wz * w_sum * norm_cdf(math.log(max(f, 1e-9) / m["need"]) / m["sigma"])
        else:
            for d, wd in zip(DURATIONS, dur_w):
                f = mech_future(m["level"], gg, d)
                if m["is_spike"]:
                    f = min(f, m["spike_cap"])
                f *= m["young_mult"]
                prob += wz * wd * norm_cdf(math.log(max(f, 1e-9) / m["need"]) / m["sigma"])

    # Late-rise term: a game that starts growing late in the window.
    late_sum = 0.0
    for gg, wg in ((p[31] - math.exp(p[32]), 0.25), (p[31], 0.5), (p[31] + math.exp(p[32]), 0.25)):
        base = mech_future(1.0, gg, d_med)
        for tau in (2, 9, 16):
            tail = sum(math.exp(clip(gg * min(t, d_med), -18.0, 18.0)) for t in range(31 - tau, 31))
            s = m["level"] * math.exp(clip(g_mean, -0.1, 0.0) * tau) * max(base - tail, 0.0)
            late_sum += wg / 3.0 * norm_cdf(
                math.log(max(s, 1e-9) / m["need"]) / max(m["sigma"], 0.35)
            )
    prob += (1.0 - prob) * m["late_p"] * clip(late_sum, 0.0, 1.0)
    return clip(prob, 1e-6, 1.0 - 1e-6)


# --------------------------------------------------------------------------
# Boosted ensemble inference.
# --------------------------------------------------------------------------

def tree_value(node, x):
    while isinstance(node, list):
        node = node[2] if x[node[0]] <= node[1] else node[3]
    return node


def gbm_probability(x):
    total = GBM_INIT
    for tree in TREES:
        total += GBM_LR * tree_value(tree, x)
    return sigmoid(total)


# --------------------------------------------------------------------------
# Week-kind posterior.
# --------------------------------------------------------------------------

def kind_posterior(drift, q90):
    weights = []
    for name, _, _, prior in KINDS:
        md, sd, mq, sq = KIND_GAUSS[name]
        ll = (
            -0.5 * ((drift - md) / sd) ** 2 - math.log(sd)
            - 0.5 * ((q90 - mq) / sq) ** 2 - math.log(sq)
        )
        weights.append(math.log(prior) + ll)
    top = max(weights)
    exps = [math.exp(w - top) for w in weights]
    total = sum(exps)
    return [e / total for e in exps]


# --------------------------------------------------------------------------
# List-length choice by expected points.
# --------------------------------------------------------------------------

GAINS = [sum(1.0 / math.log2(i + 1) for i in range(1, k + 1)) for k in range(11)]
IDEAL = GAINS[1:]


def points_for(score):
    return 2 * ((score >= 0.2) + (score >= 0.4) + (score >= 0.6))


def pb_distribution(probs):
    """Poisson-binomial count distribution (counts 0..19; 19 = overflow)."""
    dist = [0.0] * 20
    dist[0] = 1.0
    for p in probs:
        nxt = [0.0] * 20
        for c in range(20):
            if dist[c] == 0.0:
                continue
            nxt[c] += dist[c] * (1.0 - p)
            nxt[min(c + 1, 19)] += dist[c] * p
        dist = nxt
    return dist


def mask_terms(top10_probs):
    """For each subset of the top 10: (probability, per-k hit gains)."""
    m = len(top10_probs)
    terms = []
    for mask in range(1 << m):
        pp = 1.0
        gains = [0.0] * 11
        hits = 0
        for i in range(m):
            if mask & (1 << i):
                pp *= top10_probs[i]
                hits += 1
                for k in range(i + 1, 11):
                    gains[k] += 1.0 / math.log2(i + 2)
            else:
                pp *= 1.0 - top10_probs[i]
        if pp >= 1e-12:
            terms.append((pp, hits, gains))
    return terms


def expected_points(ranked_probs, posterior, per_kind_probs):
    """Expected points for list lengths 0..10."""
    expected = [0.0] * 11
    conditioned = False
    for (name, lo, hi, _), post, probs in zip(KINDS, posterior, per_kind_probs):
        if post < 1e-4:
            continue
        if name == "nothing":
            # A nothing-week pays 5 for the empty list; it does not count
            # as "conditioned" for the fallback decision below.
            expected[0] += post * 5.0
            continue
        rest_dist = pb_distribution(probs[10:])
        terms = mask_terms(probs[:10])
        ztot = 0.0
        acc = [0.0] * 11
        for pp, hits, gains in terms:
            for c in range(19):
                total = hits + c
                if total < lo or total > hi:
                    continue
                w = pp * rest_dist[c]
                if w < 1e-15:
                    continue
                ztot += w
                denom_n = min(total, 10)
                for k in range(1, 11):
                    score = gains[k] / IDEAL[max(k, denom_n) - 1]
                    acc[k] += w * points_for(score)
        if ztot > 0:
            conditioned = True
            for k in range(11):
                expected[k] += post * acc[k] / ztot
    if not conditioned:
        # No breakout kind could be conditioned on (tiny snapshot): fall
        # back to the unconditioned distribution over the averaged
        # probabilities, starting from a clean slate.
        expected = [0.0] * 11
        rest_dist = pb_distribution(ranked_probs[10:])
        terms = mask_terms(ranked_probs[:10])
        for pp, hits, gains in terms:
            for c in range(20):
                w = pp * rest_dist[c]
                if w < 1e-15:
                    continue
                total = hits + c
                if total == 0:
                    expected[0] += w * 5.0
                    continue
                denom_n = min(total, 10)
                for k in range(1, 11):
                    score = gains[k] / IDEAL[max(k, denom_n) - 1]
                    expected[k] += w * points_for(score)
    return expected


# --------------------------------------------------------------------------
# Snapshot ranking.
# --------------------------------------------------------------------------

def rank_snapshot(snapshot):
    # Drop malformed records up front: a game without a usable string id
    # can never be named in the answer, and a non-dict record would crash
    # the scoring below.  Well-formed snapshots pass through unchanged.
    games = [g for g in (snapshot.get("games") or []) if isinstance(g, dict)]
    drift, q90 = drift_summary(games)
    posterior = kind_posterior(drift, q90)

    eligible = [
        g for g in games
        if isinstance(g.get("id"), str) and as_float(g.get("visits", 0)) < 25000
    ]
    if not eligible:
        return []

    # Blended probability per kind centre, then posterior average.
    per_kind = []          # per kind: {id: prob}
    averaged = {}          # id: posterior-averaged prob
    for (name, _, _, _), post in zip(KINDS, posterior):
        centre = CENTRE[name]
        probs = {}
        for g in eligible:
            p_gbm = gbm_probability(feature_vector(g, centre))
            p_mech = mech_probability(mech_prepare(g), centre)
            blended = sigmoid(1.2 * (0.55 * logit(p_gbm) + 0.45 * logit(p_mech)))
            probs[g["id"]] = blended
            averaged[g["id"]] = averaged.get(g["id"], 0.0) + post * blended
        per_kind.append(probs)

    order = sorted(averaged, key=lambda gid: (-averaged[gid], gid))
    ranked_probs = [averaged[gid] for gid in order]
    per_kind_probs = [[probs[gid] for gid in order] for probs in per_kind]

    expected = expected_points(ranked_probs, posterior, per_kind_probs)
    best_k = 0
    for k in range(1, 11):
        if expected[k] > expected[best_k]:
            best_k = k
    return order[:best_k]


# --------------------------------------------------------------------------
# Entry point.
# --------------------------------------------------------------------------

def solve_file(in_path, out_path):
    with open(in_path, "r", encoding="utf-8-sig") as fh:
        snapshot = json.load(fh)
    try:
        ranked = rank_snapshot(snapshot)
    except Exception:
        # Never leave a case without an answer file: an empty list is a
        # valid answer (it passes nothing-weeks), a crash is not.
        ranked = []
    with open(out_path, "w", encoding="utf-8") as fh:
        json.dump({"ranked": ranked}, fh)


def main():
    in_dir = os.environ.get("MAKEFUN_INPUT_DIR", "/input")
    out_dir = os.environ.get("MAKEFUN_OUTPUT_DIR", "/output")
    names = []
    if os.path.isdir(in_dir):
        names = sorted(n for n in os.listdir(in_dir) if n.endswith(".in"))
    if names:
        os.makedirs(out_dir, exist_ok=True)
        for name in names:
            solve_file(
                os.path.join(in_dir, name),
                os.path.join(out_dir, name[:-3] + ".out"),
            )
    elif len(sys.argv) > 2:
        solve_file(sys.argv[1], sys.argv[2])


if __name__ == "__main__":
    main()
