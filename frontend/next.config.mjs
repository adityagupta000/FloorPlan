const backend = process.env.API_INTERNAL_URL || "http://127.0.0.1:5000";
export default {
  async rewrites() {
    return [
      { source: "/api/v1/:path*", destination: backend + "/api/v1/:path*" },
    ];
  },
  experimental: { proxyClientMaxBodySize: "17mb" },
};
