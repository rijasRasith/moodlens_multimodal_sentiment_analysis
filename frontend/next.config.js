/** @type {import('next').NextConfig} */
const nextConfig = {
  experimental: {
    appDir: true,
  },
  images: {
    domains: ['localhost', 'huggingface.co', 'hf.space'],
    unoptimized: true, // For static export compatibility
  },
  // For Vercel deployment
  output: process.env.NODE_ENV === 'production' ? 'export' : undefined,
  trailingSlash: true,
}

module.exports = nextConfig
