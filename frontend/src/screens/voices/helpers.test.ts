import { describe, expect, it } from "vitest";

import { takeVerdict } from "./helpers";

describe("takeVerdict", () => {
  it("says pace and speech check in plain words", () => {
    expect(takeVerdict({ wpm: 175, in_pace: true, ok: true, reason: null })).toBe("natural pace, every word clear");
    expect(takeVerdict({ wpm: 120, in_pace: false, ok: false, reason: "dropped words" })).toBe(
      "a bit slow, the speech check flagged it (dropped words)",
    );
  });
});
