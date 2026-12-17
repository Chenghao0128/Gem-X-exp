# GEM-06 production audit | 2026-12-17

Scope: raw GEM-X, two selected cohorts, 35 and 30 paired windows. An additional 25 historical tracker inputs were unavailable for this comparison. No model reruns or corrections.

| Diagnostic | Cohort 1 | Cohort 2 |
|---|---:|---:|
| Continuous paired observation |24|22|
| At least 95% paired observation |31|25|
| Also no joint observation gap longer than six frames at 30 Hz |29|25|
| Review candidates after excluding a verified role swap |29|24|

The two people retained their relative order on screen while their assigned tracks switched. The role swap invalidates one current window despite 99.12% paired observation. Visual checks were sparse and concentrated in cohort 2. The other 64 windows await review or repair. None has complete sign-off. This does not estimate the true usable yield. Nine windows account for 1,038 of 1,089 frames missing paired observations. Relaxing observation coverage to 90% adds two windows before gap screening and none after it.

Next validation requires synchronized per-role 3D usability, pair relation validity, review of identity and interaction events and purpose-specific checks. Tracking coverage and root motion alerts alone are insufficient. No native SOMA downstream benefit has been verified.
