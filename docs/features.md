# Window features

The original predictors form the base feature set. The augmented set adds, for
all seven vitals, a least-squares slope, most recent minus previous reading,
minimum, maximum, and range. Slopes run from oldest to newest in units per
observation. The publisher standardised the time gaps, so their real durations
cannot be recovered; the slope uses equally spaced indices instead.

The shock-index proxy divides standardised heart rate by one plus the absolute
standardised systolic pressure, at each timepoint. This denominator is at least
one, avoiding division by zero and unstable near-zero ratios. Its last value and
slope are features, but it is not clinical shock index. The difference between
standardised systolic and diastolic pressure is likewise a pulse-pressure proxy,
not a pressure in clinical units. Heart rate × respiratory rate and respiratory
rate × oxygen saturation provide two additional interactions. All features use
only the supplied observation window; publisher standardisation prevents their
interpretation as measurements in clinical units.
