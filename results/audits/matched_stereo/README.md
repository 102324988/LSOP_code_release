# Matched eight-image stereo audit

The two front ends see the same eight calibrated RGB images and use the same output budget, protected stereo points, and fitted ranking model. The metrics compare geometric ranking, probability-only ranking, and expected coverage. Skoltech3D's six test objects are distinct from training and calibration. The 3DLF-Scan row uses object-wise held-out development scores before applying the shared mapping. The CAD and sensor-mesh T-LESS rows share the same 15 objects.

Run `python summarize_final.py` with Python 3.10 or later to regenerate `summary.json` from the committed per-object values. The audit reports paired percentile bootstrap intervals, exact sign-randomization statistics, and median measured replay time. The six-object intervals are descriptive given the fixed trajectory and small sample. `protocol.json` records the source and development splits and checksums of the experiment inputs. Raw data and internal candidate caches are held in the experiment archive.

Primary sources include [T-LESS](https://arxiv.org/abs/1701.05498), [Skoltech3D](https://skoltech3d.appliedai.tech/), [3DLF-Scan](https://data.mendeley.com/datasets/ngvgpsvd8b/1), and [Vis-MVSNet](https://github.com/jzhangbs/Vis-MVSNet).
