/** @type {import('next').NextConfig} */
const isGithubPages = process.env.GITHUB_PAGES === 'true';
const repoName = process.env.GITHUB_REPO_NAME || 'local-ai-research-lab';

const nextConfig = {
  reactStrictMode: true,
  images: {
    unoptimized: true,
  },
  ...(isGithubPages
    ? {
        output: 'export',
        basePath: `/${repoName}`,
        assetPrefix: `/${repoName}/`,
        trailingSlash: true,
      }
    : {
        async rewrites() {
          const backendUrl =
            process.env.NEXT_PUBLIC_API_BASE_URL ||
            process.env.NEXT_PUBLIC_API_URL ||
            'http://127.0.0.1:8000';
          return [
            {
              source: '/api/backend/:path*',
              destination: `${backendUrl.replace(/\/+$/, '')}/:path*`,
            },
          ];
        },
      }),
};

module.exports = nextConfig;
