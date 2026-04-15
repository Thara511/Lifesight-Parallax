# GeoLift patch files

This folder contains LifeX's source-level fixes to Meta's
[GeoLift](https://github.com/facebookincubator/GeoLift) R package. The
upstream repo is cloned alongside this one and kept out of version
control (`GeoLift/` is in `.gitignore`) because it is used only as an
algorithmic reference.

Drop the files here on top of a fresh clone of GeoLift to reproduce the
LifeX build:

```bash
git clone https://github.com/facebookincubator/GeoLift.git
cp -R patches/geolift/R/*.R            GeoLift/R/
cp    patches/geolift/NAMESPACE        GeoLift/NAMESPACE
cp    patches/geolift/PATCH_NOTES_LIFEX.md GeoLift/
cp -R patches/geolift/tests/testthat/* GeoLift/tests/testthat/
```

See `PATCH_NOTES_LIFEX.md` for the what/why. The three issues fixed are:

1. **Wrong two-sided test statistic** (`sum(abs(x))` → `abs(sum(x))`).
2. **Two-sided CI composed from two one-sided tests** — new `TwoSidedCI()`
   helper, wired into `GeoLift()` via `ci_method = "composed"` (new default).
3. **`lookback_window` error cancellation** — `abs_lift_in_zero` now uses
   per-simulation `mean(abs(detected_lift - EffectSize))` instead of
   `abs(mean(detected_lift) - EffectSize)`.
