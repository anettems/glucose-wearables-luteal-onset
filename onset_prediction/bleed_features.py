#### Derive one cycle-timing predictor from the 2022 self-reported flow diary.
#### Join the most recent identifiable bleed start strictly before each prediction day.
#### Diary entry times are unavailable, and days without an identifiable start stay missing.

import pandas as pd

from onset_prediction.protocol import KEY
from onset_prediction.outcomes import validate_keys


BLEED_FEATURE = "days_since_bleed_start"
FLOW = "flow_volume"
BELOW_BLEED = ("not at all", "spotting / very light")
BLEEDING = ("light", "somewhat light", "moderate", "somewhat heavy", "heavy", "very heavy")
START_DAY = "last_bleed_start_day"


def read_flow_diary(path):
    #### Load only diary keys and the flow response, without phase or hormone data.
    diary = pd.read_csv(path, usecols=KEY + [FLOW])
    return diary.loc[diary.study_interval.eq(2022)].copy()


def bleed_starts(diary):
    #### Find the first day of reported light-or-heavier flow after a known lower-flow day.
    validate_keys(diary)
    ordered = diary[KEY + [FLOW]].sort_values(KEY)
    flow = ordered[FLOW].str.strip().str.lower().replace("", pd.NA)
    if not flow.dropna().isin(BELOW_BLEED + BLEEDING).all():
        raise ValueError("Unexpected flow volume in the self-report diary")

    #### A missing response or a calendar gap cannot establish the first day of bleeding.
    ordered = ordered.assign(**{FLOW: flow})
    previous = ordered.groupby(KEY[:2])[[FLOW, "day_in_study"]].shift()
    starts = (flow.isin(BLEEDING) & previous[FLOW].isin(BELOW_BLEED)
              & previous.day_in_study.eq(ordered.day_in_study - 1))
    return ordered.loc[starts, KEY].rename(columns={"day_in_study": START_DAY})


def add_bleed_feature(observations, starts):
    #### Attach the latest earlier start with a backward calendar join within each record.
    validate_keys(observations)
    joined = pd.merge_asof(
        observations.sort_values("day_in_study"), starts.sort_values(START_DAY),
        left_on="day_in_study", right_on=START_DAY, by=KEY[:2], allow_exact_matches=False)
    joined[BLEED_FEATURE] = joined.day_in_study - joined[START_DAY]
    return joined.sort_values(KEY).reset_index(drop=True)
