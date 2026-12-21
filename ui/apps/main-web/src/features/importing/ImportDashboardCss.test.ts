import { readFileSync } from "node:fs";
import { dirname, join } from "node:path";
import { fileURLToPath } from "node:url";
import { describe, expect, it } from "vitest";

const css = readFileSync(join(dirname(fileURLToPath(import.meta.url)), "importing.css"), "utf8");

function rule(selector: string): string {
  const escaped = selector.replace(/[.*+?^${}()|[\]\\]/g, "\\$&");
  const match = css.match(new RegExp(`${escaped}\\s*\\{([^}]+)\\}`));
  const body = match?.[1];
  if (!body) throw new Error(`missing CSS rule ${selector}`);
  return body;
}

describe("import dashboard 3D stacking", () => {
  it("lets the turning mark show behind the dashboard panels", () => {
    // The 3D layer sits at z-index 0; an opaque stage or full-bleed white panels hide it.
    expect(rule(".imp-dash-stage")).toMatch(/background:\s*transparent/);
    expect(rule(".imp-dash-grid")).toMatch(/padding:\s*(?!0(?:px|em|rem)?\s*;)/);
    expect(rule(".imp-dash .rp-imp")).not.toMatch(/background:\s*#ffffff\s*;/);
  });
});
