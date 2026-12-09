# Calibrated full reconstruction and coverage audit

The exact per-object scores are in the JSON records next to this file. The full-scene assessment and the conditional SOP increment use different units of analysis.

- **Full reconstruction.** DTU and Skoltech3D each use ten real objects and sixteen calibrated RGB views per object. The DTU scans are all in the GeoMVSNet published test list. None are in that repository's training or validation lists. COLMAP and GeoMVSNet independently reconstruct their own clouds with unrestricted point counts. Joint Vis-MVSNet and guarded geometry use the same inference and exactly the same point counts per scene.
- **SOP increment.** The earlier ten Skoltech3D objects are development data. The twenty scene-disjoint confirmation objects have an independent scanner reference. Geometry, SOP and six-layer depth use the same calibrated inputs, anchor, candidate pool, final budget and number of exchanges per scene. The point selections were locked before downloading the reference geometry. The SOP comparison passes the precision margin and falls short of the recall criterion.

The full-scene accuracy and completeness are bidirectional nearest-point distances capped at 20 mm, and F-score uses a fixed 4 mm threshold. The object region is fixed by the input calibration. DTU also uses its official observation mask and ground plane. These controlled-view results use the evaluation settings in each protocol and should be read alongside the reported point counts. The PyTorch memory values record tensor allocation. Recorded wall times include local hardware contention during overlapping runs.

For reconstruction commands, dependencies and weights, see the [calibrated reconstruction guide](../../../reconstruction/README.md). Data are separately available from [DTU](https://roboimagedata.compute.dtu.dk/?page_id=36) and [Skoltech3D](https://skoltech3d.appliedai.tech/).
