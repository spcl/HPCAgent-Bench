// Copyright 2026 ETH Zurich and the HPCAgent-Bench authors.
// SPDX-License-Identifier: GPL-3.0-or-later
import { describe, expect, it } from "vitest";
import { formatSpeedup, formatTokens } from "./format";

describe("formatSpeedup", () => {
  it("uses two decimals below 10x and one at and above", () => {
    expect(formatSpeedup(2)).toBe("2.00×");
    expect(formatSpeedup(9.999)).toBe("10.00×");
    expect(formatSpeedup(10)).toBe("10.0×");
    expect(formatSpeedup(16.345)).toBe("16.3×");
  });
});

describe("formatTokens", () => {
  it("names millions with two decimals and thousands as K", () => {
    expect(formatTokens(2, "n/a")).toBe("2.00M");
    expect(formatTokens(0.71, "n/a")).toBe("710K");
    expect(formatTokens(null, "n/a")).toBe("n/a");
    expect(formatTokens(null, "Not recorded")).toBe("Not recorded");
  });
});
