'use client'

import { useState } from 'react'
import HeroSection from '@/components/HeroSection'
import ModelComparison from '@/components/ModelComparison'
import PredictionInterfaceIframe from '@/components/PredictionInterfaceIframe'
import ProjectOverview from '@/components/ProjectOverview'
import ResearchHighlights from '@/components/ResearchHighlights'

export default function HomePage() {
  const [activeSection, setActiveSection] = useState('hero')

  return (
    <div className="min-h-screen">
      {/* Hero Section */}
      <section id="hero" className="relative">
        <HeroSection />
      </section>

      {/* Project Overview */}
      <section id="overview" className="py-16 bg-white">
        <ProjectOverview />
      </section>

      {/* Research Highlights */}
      <section id="research" className="py-16 bg-gray-50">
        <ResearchHighlights />
      </section>

      {/* Model Comparison */}
      <section id="models" className="py-16 bg-white">
        <ModelComparison />
      </section>

      {/* Live Prediction Interface */}
      <section id="demo" className="py-16 bg-gradient-to-br from-primary-50 to-purple-50">
        <PredictionInterfaceIframe />
      </section>
    </div>
  )
}
