A second pass over the finished repository by a separate AI agent, with other public data than the first tests. Its pass marks were written before the runs:
at least 93 % on PHerc1447 (missed: 75.9 %, or 92.3 % where both wraps lie on an exported passage), v3 at most 2 points below the published store on PHercParis4 wraps
(met on w059-063, missed on w110-112; w085-088, w095-097 and w101-103 were added after that miss, and missed too), median distance to ATLAS-15k patches at most 3 voxels (met).

- pherc1447_wraps.txt, paris4_wraps.txt: mesh_pairs.py, then t1_clean.py (the 0.15 rule; added after seeing the first PHerc1447 result)
- paris4_same_rays.txt: same_rays.py and who.py
- atlas_position.txt: atlas_position.py
- paris4_shell_gate.txt: gate.py, a second implementation of villa's shell rule
The scripts expect the stores and meshes in the folders named inside them.
