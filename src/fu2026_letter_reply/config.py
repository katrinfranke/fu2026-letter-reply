"""Constants shared across stages. A constant used by one script only stays in that script, next to its use.

Mouse: Fu et al.'s nine 'imagenet' scans and their paper models (CNN ensembles); the main sample is the top-75 %
selection, 150 neurons per scan (stage B), sizes by the slope rule (stage C), everything scored on the seed sibling
(the paper configuration retrained with four new seeds, stage A).
"""

# ---- mouse ------------------------------------------------------------------------------------------------------
FU_SCANS = ("26426-11-19", "26614-4-11", "26614-7-12", "26726-1-13", "26865-5-17", "26872-7-18", "28340-2-18",
            "28447-2-12", "28543-3-18")  # 30746-2-11 (imagenet_v2_gray) excluded
N_PER_SCAN = 150  # neurons drawn per scan from Fu et al.'s top-75 % selection (seed 0)

MAIN_SET = "{scan}_fu_top75_n150_slope_mrf_gsf"  # records: MEIs, surrounds, sizes on Fu et al.'s paper model
EVAL_SUFFIX = "_seedsib"  # the same stimuli scored on the seed sibling (held-out evaluator)


def main_set(scan):
    return MAIN_SET.format(scan=scan)


def eval_set(scan):
    return main_set(scan) + EVAL_SUFFIX


# ---- size tuning and groups -------------------------------------------------------------------------------------
PEAK_SI = 0.05  # a neuron "has a peak" when SI >= 0.05
# The slope rule's rates (0.1 %/deg mouse, 5 %/deg macaque) and read-out steps: common.size_tuning.SLOPE_RATES.
