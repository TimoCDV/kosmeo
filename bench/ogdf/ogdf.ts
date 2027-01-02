// Everything the harness knows about OGDF, which is under the GPL: a run touches it only with --ogdf. See README.md.
import { execFileSync } from "node:child_process";
import { readFileSync } from "node:fs";
import { cpus, platform } from "node:os";
import { join } from "node:path";

const HERE = import.meta.dirname;
const PROGRAM = join(HERE, "build/bin", platform() === "win32" ? "ogdf_layout.exe" : "ogdf_layout");

interface OgdfLayout {
  /** The family of matrix.ts that it is compared in. */
  family: string;
  /** Its name in main.cpp. */
  layout: string;
  settings: string;
}

const settingsOf = (name: string) => `${name}, defaults; nodes 14 wide; one thread`;

export const OGDF_LAYOUTS: Readonly<Record<string, OgdfLayout>> = {
  "OGDF balloon": { family: "balloon", layout: "balloon", settings: settingsOf("BalloonLayout") },
  "OGDF circular": { family: "circle", layout: "circular", settings: settingsOf("CircularLayout") },
  "OGDF radial tree": { family: "radial", layout: "radial tree", settings: settingsOf("RadialTreeLayout") },
};

/** Names the OGDF layouts to compare in a family of matrix.ts. */
export function ogdfRivals(family: string): string[] {
  return Object.keys(OGDF_LAYOUTS).filter((name) => OGDF_LAYOUTS[name].family === family);
}

/** Gives the command that draws one graph file into one position file. */
export function ogdfCommand(layout: string, graphFile: string, positionFile: string, dims: number, seed: number): string[] {
  return [PROGRAM, graphFile, positionFile, layout, `${dims}`, `${seed}`];
}

/** Downloads OGDF and compiles the program, or does next to nothing when both are there. */
export function buildOgdf(): void {
  const cmake = (...args: string[]) => execFileSync("cmake", args, { cwd: HERE, stdio: "inherit" });
  cmake("-S", ".", "-B", "build");
  cmake("--build", "build", "--config", "Release", "--target", "ogdf_layout", "--parallel", `${cpus().length}`);
}

/** Reads the pinned release from CMakeLists.txt. */
export function ogdfVersion(): string | undefined {
  return /^# (\S+), by its commit/m.exec(readFileSync(join(HERE, "CMakeLists.txt"), "utf8"))?.[1];
}
