/** @type {import('next').NextConfig} */
const nextConfig = {
  experimental: {
    appDir: true,
  },
  images: {
    domains: ['localhost', 'huggingface.co', 'hf.space'],
    unoptimized: true, // For static export compatibility
  },
  env: {
    NEXT_PUBLIC_API_URL: process.env.NEXT_PUBLIC_API_URL || 'https://your-space-name.hf.space',
    NEXT_PUBLIC_HF_SPACE_URL: process.env.NEXT_PUBLIC_HF_SPACE_URL || 'https://your-space-name.hf.space',
  },
  // For Vercel deployment
  output: process.env.NODE_ENV === 'production' ? 'export' : undefined,
  trailingSlash: true,
  async rewrites() {
    return [
      {
        source: '/api/:path*',
        destination: `${process.env.NEXT_PUBLIC_API_URL}/api/:path*`,
      },
    ]
  },
}

module.exports = nextConfig
