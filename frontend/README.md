# Multimodal Sentiment Analysis - Frontend

A modern, production-ready Next.js frontend for the advanced multimodal sentiment analysis research project. Built with TypeScript, Tailwind CSS, and optimized for deployment on Vercel with Hugging Face Spaces backend integration.

## 🚀 Features

### Core Functionality
- **Live Model Demo**: Interactive interface to test all 5 trained models
- **Model Comparison**: Comprehensive performance analysis and visualization
- **Research Presentation**: Professional showcase of Phase 1, Run 1 results
- **Responsive Design**: Optimized for desktop, tablet, and mobile devices

### Technical Highlights
- **Next.js 14**: App Router, Server Components, and modern React patterns
- **TypeScript**: Full type safety and enhanced developer experience
- **Tailwind CSS**: Utility-first styling with custom design system
- **Framer Motion**: Smooth animations and micro-interactions
- **Modular Architecture**: Reusable components and clean code organization

### UI/UX Excellence
- **Professional Design**: Clean, modern interface with consistent branding
- **Interactive Components**: Drag & drop, real-time predictions, smooth transitions
- **Accessibility**: WCAG compliant with keyboard navigation and screen reader support
- **Performance**: Optimized loading, lazy loading, and efficient rendering

## 📋 Prerequisites

- Node.js 18+ and npm/yarn
- Access to trained models (via Hugging Face Spaces or local API)

## 🛠️ Installation

```bash
# Clone the repository
git clone https://github.com/your-username/multimodal-sentiment-analysis.git
cd multimodal-sentiment-analysis/frontend

# Install dependencies
npm install
# or
yarn install

# Set up environment variables
cp .env.example .env.local
# Edit .env.local with your configuration
```

## ⚙️ Configuration

### Environment Variables

Create a `.env.local` file with the following configuration:

```env
# Required: Backend API Configuration
NEXT_PUBLIC_API_URL=https://your-space-name.hf.space
NEXT_PUBLIC_HF_SPACE_URL=https://your-space-name.hf.space

# Optional: Application Metadata
NEXT_PUBLIC_APP_NAME=Multimodal Sentiment Analysis
NEXT_PUBLIC_APP_VERSION=1.0.0
```

### API Integration

The frontend is designed to work with:
1. **Hugging Face Spaces** (recommended for production)
2. **Local development server** (for testing)
3. **Mock API** (for demo purposes when backend is unavailable)

## 🚀 Development

```bash
# Start development server
npm run dev
# or
yarn dev

# Open http://localhost:3000 in your browser
```

### Development Features
- **Hot Reload**: Instant updates during development
- **TypeScript Checking**: Real-time type checking and error reporting
- **Linting**: ESLint configuration for code quality
- **Mock API**: Fallback demo mode when backend is unavailable

## 🏗️ Build & Deployment

### Build for Production

```bash
# Create optimized production build
npm run build
# or
yarn build

# Start production server locally
npm start
# or
yarn start
```

### Deploy to Vercel (Recommended)

1. **Connect Repository**:
   ```bash
   # Install Vercel CLI
   npm i -g vercel

   # Deploy
   vercel
   ```

2. **Environment Variables**:
   Set up the following in Vercel dashboard:
   - `NEXT_PUBLIC_API_URL`
   - `NEXT_PUBLIC_HF_SPACE_URL`

3. **Custom Domain** (Optional):
   Configure your custom domain in Vercel settings

### Alternative Deployment Options

- **Netlify**: Static export compatible
- **GitHub Pages**: Static hosting with GitHub Actions
- **Self-hosted**: Docker container or traditional server

## 📁 Project Structure

```
frontend/
├── app/                    # Next.js App Router
│   ├── globals.css        # Global styles
│   ├── layout.tsx         # Root layout
│   └── page.tsx           # Home page
├── components/            # React components
│   ├── HeroSection.tsx    # Landing hero
│   ├── ModelComparison.tsx # Model performance comparison
│   ├── PredictionInterface.tsx # Live demo interface
│   ├── ProjectOverview.tsx # Research overview
│   ├── ResearchHighlights.tsx # Key findings
│   ├── Navbar.tsx         # Navigation
│   └── Footer.tsx         # Footer
├── lib/                   # Utilities and API
│   └── api.ts            # API client and mock functions
├── types/                 # TypeScript definitions
│   └── index.ts          # Core types
├── public/               # Static assets
├── styles/               # Additional styles
└── config files          # Next.js, Tailwind, TypeScript configs
```

## 🎨 Design System

### Color Palette
- **Primary**: Blue tones (#3B82F6 family)
- **Secondary**: Gray scale (#64748B family)
- **Success**: Green (#22C55E family)
- **Warning**: Yellow/Orange (#F59E0B family)
- **Danger**: Red (#EF4444 family)

### Typography
- **Font**: Inter (Google Fonts)
- **Mono**: JetBrains Mono
- **Responsive**: Fluid typography with Tailwind utilities

### Components
- **Cards**: Consistent shadow and border radius
- **Buttons**: Multiple variants with hover states
- **Forms**: Accessible inputs with validation states
- **Modals**: Smooth animations and focus management

## 🔌 API Integration

### Endpoints Used
```typescript
// Health check
GET /health

// Sentiment prediction
POST /predict
{
  text?: string,
  image?: File,
  model: string,
  mode: 'text' | 'image' | 'multimodal'
}

// Model information
GET /models

// Training metrics (optional)
GET /metrics/:model
```

### Error Handling
- **Network errors**: Graceful fallback to demo mode
- **API timeouts**: 30-second timeout with retry logic
- **Validation errors**: User-friendly error messages
- **Rate limiting**: Automatic backoff and retry

## 🧪 Testing

```bash
# Run type checking
npm run type-check

# Run linting
npm run lint

# Run build test
npm run build
```

### Manual Testing Checklist
- [ ] All 5 models load and predict correctly
- [ ] Text-only, image-only, and multimodal inputs work
- [ ] File upload validates size and format
- [ ] Responsive design works on mobile/tablet/desktop
- [ ] Animations are smooth and accessible
- [ ] Error states display appropriately

## 📊 Performance

### Optimization Features
- **Code Splitting**: Automatic route-based splitting
- **Image Optimization**: Next.js Image component
- **Lazy Loading**: Components and images load on demand
- **Bundle Analysis**: Webpack bundle analyzer integration
- **Caching**: Optimal caching headers and strategies

### Performance Metrics
- **First Contentful Paint**: < 1.5s
- **Largest Contentful Paint**: < 2.5s
- **Cumulative Layout Shift**: < 0.1
- **First Input Delay**: < 100ms

## 🔒 Security

### Security Features
- **Content Security Policy**: Configured for production
- **HTTPS Only**: Enforced in production
- **Input Validation**: Client and server-side validation
- **File Upload Security**: Type and size validation
- **XSS Protection**: React's built-in protection + additional measures

## 🌍 Accessibility

### A11y Features
- **WCAG 2.1 AA Compliance**: Meets accessibility standards
- **Keyboard Navigation**: Full keyboard support
- **Screen Reader Support**: Proper ARIA labels and descriptions
- **Color Contrast**: Meets contrast ratio requirements
- **Focus Management**: Logical focus flow and visible focus indicators

## 🤝 Contributing

1. **Fork the repository**
2. **Create feature branch**: `git checkout -b feature/amazing-feature`
3. **Commit changes**: `git commit -m 'Add amazing feature'`
4. **Push to branch**: `git push origin feature/amazing-feature`
5. **Open Pull Request**

### Code Standards
- **TypeScript**: Strict mode enabled
- **ESLint**: Airbnb configuration with custom rules
- **Prettier**: Consistent code formatting
- **Conventional Commits**: Standardized commit messages

## 📈 Analytics & Monitoring

### Optional Integration
- **Google Analytics**: User behavior tracking
- **Sentry**: Error monitoring and performance tracking
- **Hotjar**: User experience analytics
- **Vercel Analytics**: Core web vitals and performance metrics

## 🔧 Troubleshooting

### Common Issues

**Build Errors**:
```bash
# Clear Next.js cache
rm -rf .next
npm run build
```

**API Connection Issues**:
- Check `NEXT_PUBLIC_API_URL` in environment variables
- Verify Hugging Face Space is running
- Check browser console for CORS errors

**Styling Issues**:
```bash
# Rebuild Tailwind
npm run build:css
```

**TypeScript Errors**:
```bash
# Check types
npm run type-check
```

## 📞 Support

- **Documentation**: [Project Wiki](https://github.com/your-username/multimodal-sentiment-analysis/wiki)
- **Issues**: [GitHub Issues](https://github.com/your-username/multimodal-sentiment-analysis/issues)
- **Discussions**: [GitHub Discussions](https://github.com/your-username/multimodal-sentiment-analysis/discussions)

## 📄 License

This project is licensed under the MIT License - see the [LICENSE](../LICENSE) file for details.

## 🙏 Acknowledgments

- **Research**: Based on Phase 1, Run 1 multimodal sentiment analysis research
- **Design**: Inspired by modern AI research presentation best practices
- **Technology**: Built with Next.js, React, TypeScript, and Tailwind CSS
- **Deployment**: Optimized for Vercel and Hugging Face Spaces integration

---

**Project Status**: ✅ Phase 1, Run 1 Complete | 🚧 Phase 1, Run 2 Planning

For the complete research documentation, see [RESEARCH_PAPER_PHASE1_RUN1_COMPREHENSIVE.md](../RESEARCH_PAPER_PHASE1_RUN1_COMPREHENSIVE.md)
