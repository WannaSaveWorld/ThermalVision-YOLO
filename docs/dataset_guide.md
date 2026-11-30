# Dataset acquisition and preparation

FLIR: https://oem.flir.com/solutions/automotive/adas-dataset-form/

LLVIP: https://bupt-ai-cz.github.io/LLVIP/

As checked on 2026-11-29, the LLVIP official homepage asks for full name, email, institution and region, then sends access instructions by email. The project does not submit identity information on the user's behalf or bypass this step. FLIR acquisition may likewise require its application/login flow.

Raw data go under data/raw and are never edited. Generated labels and split manifests go under data/prepared. All of data/ is git-ignored. Use the exact issued dataset version and document categories rather than copying class IDs or image counts from another repository.

For LLVIP, the current converter explicitly assumes Pascal VOC one-based inclusive boxes and a flat Annotations folder. Inspect the issued annotations before conversion. Pair checks establish matching dimensions and names, not physical registration quality. The first-two-character group split is a reproducible heuristic; inspect capture sequence metadata before making a scene-independent claim.

Synthetic smoke images are generated separately under data/synthetic-smoke. They cannot be used to report FLIR/LLVIP accuracy or project quality.
