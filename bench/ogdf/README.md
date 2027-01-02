# OGDF

[OGDF](https://ogdf.net) is the only library found that draws balloon trees as kosmeo does, and it has a circle and a radial tree to compare with. It is under the GPL (version 2 or 3), so it is kept apart from the rest of the benchmark:

- **Everything about it is in this folder**: the program (`main.cpp`), its build (`CMakeLists.txt`) and what the harness knows of it (`ogdf.ts`).
- **A run leaves it out unless asked**: without `--ogdf` nothing of it is downloaded, compiled or run.
- **It runs as a process of its own.** The harness gives it a graph file and reads back a file of positions. Nothing of OGDF is linked with kosmeo, copied into this repository or shipped in a package, and the compiled program stays in `bench/ogdf/build/`, which git ignores. Don't hand that program on: it contains OGDF, so the GPL applies to it.

```bash
cd bench
npm run bench -- --ogdf --only balloon,circle,radial --env native
```

It needs git, CMake 3.24 and a C++20 compiler. The first run downloads OGDF at the commit in `CMakeLists.txt` and compiles it, which takes long; later runs reuse `bench/ogdf/build/`. To remove OGDF, delete that folder.
