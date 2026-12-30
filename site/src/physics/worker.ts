// Runs the physics analysis off the main thread.
import type { Node } from "../nso";
import { analyse } from "./physics";

self.onmessage = (e: MessageEvent<{ id: number; tree: Node; mmPerUnit: number; material: string }>) => {
  const { id, tree, mmPerUnit, material } = e.data;
  try {
    self.postMessage({ id, result: analyse(tree, mmPerUnit, material) });
  } catch (err) {
    self.postMessage({ id, error: String(err) });
  }
};
