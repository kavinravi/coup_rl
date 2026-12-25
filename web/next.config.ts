import type { NextConfig } from "next";

const config: NextConfig = {
  outputFileTracingIncludes: { "/api/games": ["./models/**"], "/api/games/[id]": ["./models/**"] }, // the bots' weights
  devIndicators: false,
  serverExternalPackages: ["@electric-sql/pglite"],
};
export default config;
