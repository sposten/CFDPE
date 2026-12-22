# The lid-driven cavity as an OpenFOAM case

Re = 100, 128 x 128 cells, for the OpenCFD line (openfoam.com, v2606 or similar), solver `icoFoam`.

```bash
blockMesh && checkMesh && icoFoam > log.icoFoam
python3 ../compare_openfoam.py postProcessing/centerline
```

**Status:** written from the v2606 tutorial case's syntax. It was not run by the author of this guide.
For the OpenFOAM Foundation line (openfoam.org, v14), see the guide's OpenFOAM section for the differences.
