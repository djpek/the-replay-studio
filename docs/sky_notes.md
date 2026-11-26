# How LMU's sky works (from the extracted Core files)

Source folder: `~/lmu-analysis/analysis/sky_audit_2026-11-26/core_all_runtime_capture_2026-11-26/`

## Sky colour
- Middleware: **SilverLining** (Sundog Software). Config: `all_core_remaining/Shared/Weather/SilverLining.config`.
- Shader: `Shared/Weather/Sky-Hosek-Wilkie-HDR.fx`. **Hosek-Wilkie** sky model blended with the
  **Perez** model (`HosekRadiances.w` = blend), then lerped to a flat overcast colour
  (`overcast.y`), then fogged (`fog.xyz`, density `fog.w`).
- Config values that matter: `ground-albedo 0.15`, `sun-width-degrees 0.5`,
  `sun-transmission-scale 7`, `sun-scattered-scale 2`, `force-monochrome-ambient yes`,
  `disable-tone-mapping no`.
- Blender equivalent: Sky Texture, `HOSEK_WILKIE` (Blender 5.3 also has single/multiple scattering).

## Clouds
Two kinds:
1. **Billboard sprites** (`offline_Sky_nolimit/Cloud*/Cirrus*`), shader **L2CLOUDSV2** =
   `Shared/coreshaders/ps30_cloudsV2.psh`. Per cloud, three textures:
   - `_cloud_ov`: R = density (albedo gradient + ambient occlusion), G = opacity
   - `_tlr_ov`: R = lit from the right, G = from the left, B = from the top
   - `_bbf_ov`: R = lit from the bottom, G = from the back, B = from the front
   - light vector in sprite space (x = right, y = front x `DirectionYScalar` 0.5, z = top),
     normalised; each squared component picks the matching map; sum = `combined`.
   - `light = 0.1 + 0.9*combined + (4*bf^2048 + 1*bf^8) * sqrt(combined)`, bf = sun-behind-cloud
     (silver lining).
   - `albedo = lerp(GradientMin, GradientMax, density*combined)^2`
     (CloudThickLower01: min 0.79/0.84/0.91, max 1/1/1).
   - `colour = (Diffuse.Clear 1.5 * sun / pi * light + irradiance(normal) * Ambient.Scalar 2 * AO) * albedo`
   - `alpha = saturate(2*vis) * opacity^lerp(8, 1, vis)`: low visibility = sharper, thinner clouds.
2. **WC dome** (`WCCLOUD.GMT`, `wccloudupper.gmt`, `wccloudv.gmt`): 25-vertex caps 11 km and
   16.5 km across with `WCCLOUD.DDS` (32 px), same L2CLOUDSV2 shader.
3. SilverLining's own layers (cumulus mediocris voxels, cirrus `cirrus.tga`, stratus deck) are
   configured too (`cumulus-mediocris-*`, `cirrus-*`, `stratus-*`).

Implemented in `tools/render_blender.py` -> `add_game_clouds()` (default; `LMU_SKY=hdri` for the
old photo sky). Textures converted by `tools/prep_clouds.py` into `models/clouds/`.

## Spray
`Shared/coreshaders/ps30_rainSprayCloud.psh` + `vs30_blinnCloudParticle.vsh`: soft camera-facing
particles, one texture x vertex colour, lit by ambient (irradiance cube) + sun with shadows,
fogged. Texture not located yet.

## Weather in replays
- Trailer event JSON only has event type / scene / session (no weather).
- Candidates in the event stream: class 3 type 48 (driver 255, floats ~73.6 / 23.8 / 50.6 / 2430,
  count goes up through the session) and class 3 type 60. Needs a wet replay to compare.
