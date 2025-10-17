'use client'

import { useState } from 'react'
import { motion, AnimatePresence } from 'framer-motion'
import { 
  FileText, 
  Download, 
  ExternalLink, 
  BarChart3,
  Users,
  Globe,
  Award,
  BookOpen,
  Code2,
  Database,
  TrendingUp,
  Lightbulb,
  Target,
  Zap,
  Brain,
  Eye,
  MessageSquare
} from 'lucide-react'

const researchMetrics = [
  {
    title: 'Best Model Performance',
    value: '90.86%',
    subtitle: 'Two-Stage Training Accuracy',
    icon: Award,
    color: 'text-yellow-600 bg-yellow-100'
  },
  {
    title: 'F1-Score Achievement',
    value: '0.9023',
    subtitle: 'Macro-averaged F1',
    icon: TrendingUp,
    color: 'text-green-600 bg-green-100'
  },
  {
    title: 'Training Efficiency',
    value: '19 min',
    subtitle: 'All 5 models on Tesla T4',
    icon: Zap,
    color: 'text-purple-600 bg-purple-100'
  },
  {
    title: 'Model Variants',
    value: '5',
    subtitle: 'Different fusion strategies',
    icon: Brain,
    color: 'text-blue-600 bg-blue-100'
  }
]

const keyFindings = [
  {
    title: 'Two-Stage Learning Superiority',
    description: 'Progressive training (text-only → multimodal) consistently outperformed end-to-end approaches by 2.5% F1-score improvement.',
    impact: 'High',
    category: 'Architecture',
    icon: Brain,
    details: [
      'Text-only pre-training establishes strong uni-modal foundation',
      'Gradual multimodal integration prevents feature interference',
      'Achieves optimal balance between modality-specific and fusion learning'
    ]
  },
  {
    title: 'Cross-Modal Attention Effectiveness',
    description: 'Multi-head attention mechanisms achieved highest precision (0.914) and AUC (0.968), demonstrating superior discriminative power.',
    impact: 'High',
    category: 'Attention',
    icon: Eye,
    details: [
      'Bidirectional text-image attention captures complementary information',
      '8-head architecture optimal for cross-modal feature alignment',
      'Significant improvement in minority class recognition'
    ]
  },
  {
    title: 'Face-Aware Processing Benefits',
    description: '100% face coverage in CelebA enabled optimal utilization of facial expression features, contributing to consistent performance gains.',
    impact: 'Medium',
    category: 'Vision',
    icon: MessageSquare,
    details: [
      'Dynamic attention modulation based on facial characteristics',
      'Improved sentiment discrimination for face-present samples',
      'Consistent performance across all facial expression types'
    ]
  },
  {
    title: 'Gating Mechanism Insights',
    description: 'Dynamic modality weighting showed unexpected underperformance, indicating need for refined gating strategies in Phase 1, Run 2.',
    impact: 'Medium',
    category: 'Fusion',
    icon: Target,
    details: [
      'Simple concatenation outperformed complex gating by 1.76%',
      'Over-regularization suspected in current gating implementation',
      'Opportunity for hyperparameter optimization and architecture refinement'
    ]
  }
]

const publications = [
  {
    title: 'Multimodal Sentiment Analysis with Advanced Attention Fusion and Face-Aware Processing',
    type: 'Research Paper',
    status: 'Complete',
    authors: 'Rasith Novfal S',
    venue: 'Phase 1, Run 1 - Technical Report',
    date: 'October 2025',
    pages: '50+',
    abstract: 'Comprehensive analysis of Phase 1, Run 1 implementation featuring five advanced multimodal fusion architectures...',
    keywords: ['Multimodal Learning', 'Sentiment Analysis', 'Attention Mechanisms', 'Face Processing'],
    downloadable: true
  }
]

const impactMetrics = [
  {
    label: 'Research Contributions',
    items: [
      'Novel face-aware gating mechanism',
      'Two-stage progressive training strategy',
      'Comprehensive evaluation framework',
      'Production-ready training pipeline'
    ]
  },
  {
    label: 'Technical Achievements',
    items: [
      '90%+ accuracy across multiple architectures',
      'Sub-20 minute training for all models',
      'Google Colab optimization for accessibility',
      'Reproducible research with full documentation'
    ]
  },
  {
    label: 'Practical Applications',
    items: [
      'Social media sentiment monitoring',
      'Human-computer interaction systems',
      'Content moderation platforms',
      'Mental health assessment tools'
    ]
  }
]

export default function ResearchHighlights() {
  const [selectedFinding, setSelectedFinding] = useState<number | null>(null)
  const [activeTab, setActiveTab] = useState('findings')

  const getImpactColor = (impact: string) => {
    switch (impact) {
      case 'High': return 'bg-red-100 text-red-800 border-red-200'
      case 'Medium': return 'bg-yellow-100 text-yellow-800 border-yellow-200'
      case 'Low': return 'bg-green-100 text-green-800 border-green-200'
      default: return 'bg-gray-100 text-gray-800 border-gray-200'
    }
  }

  return (
    <div className="max-w-7xl mx-auto px-4 sm:px-6 lg:px-8">
      {/* Section Header */}
      <motion.div
        initial={{ opacity: 0, y: 30 }}
        whileInView={{ opacity: 1, y: 0 }}
        transition={{ duration: 0.8 }}
        className="text-center mb-16"
      >
        <div className="inline-flex items-center px-4 py-2 bg-primary-100 rounded-full mb-6">
          <FileText className="w-5 h-5 text-primary-600 mr-2" />
          <span className="text-primary-700 font-medium">Research Highlights</span>
        </div>
        
        <h2 className="text-4xl md:text-5xl font-bold text-gray-900 mb-6">
          Scientific Contributions
        </h2>
        
        <p className="text-xl text-gray-600 max-w-3xl mx-auto">
          Phase 1, Run 1 establishes strong foundational results with novel architectural 
          innovations and comprehensive experimental validation.
        </p>
      </motion.div>

      {/* Research Metrics */}
      <motion.div
        initial={{ opacity: 0, y: 40 }}
        whileInView={{ opacity: 1, y: 0 }}
        transition={{ duration: 0.8, delay: 0.2 }}
        className="grid grid-cols-2 md:grid-cols-4 gap-6 mb-16"
      >
        {researchMetrics.map((metric, index) => (
          <motion.div
            key={metric.title}
            initial={{ opacity: 0, y: 30 }}
            whileInView={{ opacity: 1, y: 0 }}
            transition={{ duration: 0.6, delay: 0.2 + index * 0.1 }}
            className="card p-6 text-center hover:shadow-lg transition-all duration-300"
            whileHover={{ y: -5 }}
          >
            <div className={`inline-flex items-center justify-center w-12 h-12 rounded-xl mb-4 ${metric.color}`}>
              <metric.icon className="w-6 h-6" />
            </div>
            <div className="text-2xl font-bold text-gray-900 mb-1">
              {metric.value}
            </div>
            <div className="text-sm font-medium text-gray-900 mb-1">
              {metric.title}
            </div>
            <div className="text-xs text-gray-600">
              {metric.subtitle}
            </div>
          </motion.div>
        ))}
      </motion.div>

      {/* Navigation Tabs */}
      <motion.div
        initial={{ opacity: 0, y: 20 }}
        whileInView={{ opacity: 1, y: 0 }}
        transition={{ duration: 0.6, delay: 0.4 }}
        className="flex justify-center mb-12"
      >
        <div className="flex bg-gray-100 rounded-xl p-1">
          {[
            { id: 'findings', label: 'Key Findings', icon: Lightbulb },
            { id: 'publications', label: 'Publications', icon: BookOpen },
            { id: 'impact', label: 'Impact', icon: Globe }
          ].map((tab) => (
            <button
              key={tab.id}
              onClick={() => setActiveTab(tab.id)}
              className={`flex items-center space-x-2 px-6 py-3 rounded-lg font-medium transition-all duration-200 ${
                activeTab === tab.id
                  ? 'bg-white text-primary-600 shadow-sm'
                  : 'text-gray-600 hover:text-gray-900'
              }`}
            >
              <tab.icon className="w-4 h-4" />
              <span>{tab.label}</span>
            </button>
          ))}
        </div>
      </motion.div>

      {/* Tab Content */}
      <AnimatePresence mode="wait">
        {activeTab === 'findings' && (
          <motion.div
            key="findings"
            initial={{ opacity: 0, y: 20 }}
            animate={{ opacity: 1, y: 0 }}
            exit={{ opacity: 0, y: -20 }}
            transition={{ duration: 0.5 }}
            className="space-y-6 mb-16"
          >
            {keyFindings.map((finding, index) => (
              <motion.div
                key={finding.title}
                initial={{ opacity: 0, y: 30 }}
                animate={{ opacity: 1, y: 0 }}
                transition={{ duration: 0.6, delay: index * 0.1 }}
                className={`card-hover cursor-pointer ${
                  selectedFinding === index ? 'ring-2 ring-primary-500' : ''
                }`}
                onClick={() => setSelectedFinding(selectedFinding === index ? null : index)}
              >
                <div className="p-6">
                  <div className="flex items-start justify-between mb-4">
                    <div className="flex items-start space-x-4 flex-1">
                      <div className="flex-shrink-0">
                        <div className="inline-flex items-center justify-center w-12 h-12 bg-primary-100 rounded-xl">
                          <finding.icon className="w-6 h-6 text-primary-600" />
                        </div>
                      </div>
                      <div className="flex-1">
                        <div className="flex items-center space-x-3 mb-2">
                          <h3 className="text-xl font-semibold text-gray-900">
                            {finding.title}
                          </h3>
                          <span className={`inline-flex items-center px-2 py-1 rounded-full text-xs font-medium border ${getImpactColor(finding.impact)}`}>
                            {finding.impact} Impact
                          </span>
                          <span className="inline-flex items-center px-2 py-1 rounded-full text-xs font-medium bg-gray-100 text-gray-700">
                            {finding.category}
                          </span>
                        </div>
                        <p className="text-gray-600 leading-relaxed">
                          {finding.description}
                        </p>
                      </div>
                    </div>
                  </div>

                  <AnimatePresence>
                    {selectedFinding === index && (
                      <motion.div
                        initial={{ height: 0, opacity: 0 }}
                        animate={{ height: 'auto', opacity: 1 }}
                        exit={{ height: 0, opacity: 0 }}
                        transition={{ duration: 0.3 }}
                        className="border-t border-gray-200 pt-4 mt-4"
                      >
                        <h4 className="text-sm font-semibold text-gray-900 mb-3">Detailed Analysis:</h4>
                        <div className="space-y-2">
                          {finding.details.map((detail, detailIndex) => (
                            <div key={detailIndex} className="flex items-start space-x-2">
                              <div className="w-1.5 h-1.5 bg-primary-500 rounded-full mt-2 flex-shrink-0" />
                              <span className="text-sm text-gray-700">{detail}</span>
                            </div>
                          ))}
                        </div>
                      </motion.div>
                    )}
                  </AnimatePresence>
                </div>
              </motion.div>
            ))}
          </motion.div>
        )}

        {activeTab === 'publications' && (
          <motion.div
            key="publications"
            initial={{ opacity: 0, y: 20 }}
            animate={{ opacity: 1, y: 0 }}
            exit={{ opacity: 0, y: -20 }}
            transition={{ duration: 0.5 }}
            className="mb-16"
          >
            {publications.map((pub, index) => (
              <motion.div
                key={pub.title}
                initial={{ opacity: 0, y: 30 }}
                animate={{ opacity: 1, y: 0 }}
                transition={{ duration: 0.6, delay: index * 0.1 }}
                className="card p-8"
              >
                <div className="flex items-start justify-between mb-6">
                  <div className="flex-1">
                    <div className="flex items-center space-x-3 mb-3">
                      <span className="inline-flex items-center px-3 py-1 rounded-full text-sm font-medium bg-primary-100 text-primary-800">
                        {pub.type}
                      </span>
                      <span className="inline-flex items-center px-3 py-1 rounded-full text-sm font-medium bg-green-100 text-green-800">
                        {pub.status}
                      </span>
                    </div>
                    
                    <h3 className="text-2xl font-bold text-gray-900 mb-2">
                      {pub.title}
                    </h3>
                    
                    <div className="flex flex-wrap items-center gap-4 text-sm text-gray-600 mb-4">
                      <span className="flex items-center">
                        <Users className="w-4 h-4 mr-1" />
                        {pub.authors}
                      </span>
                      <span className="flex items-center">
                        <BookOpen className="w-4 h-4 mr-1" />
                        {pub.venue}
                      </span>
                      <span className="flex items-center">
                        <FileText className="w-4 h-4 mr-1" />
                        {pub.pages} pages
                      </span>
                      <span>{pub.date}</span>
                    </div>
                  </div>
                  
                  {pub.downloadable && (
                    <div className="flex space-x-2">
                      <button className="btn-secondary flex items-center space-x-2">
                        <Download className="w-4 h-4" />
                        <span>Download PDF</span>
                      </button>
                      <button className="btn-ghost p-2">
                        <ExternalLink className="w-4 h-4" />
                      </button>
                    </div>
                  )}
                </div>
                
                <div className="bg-gray-50 rounded-lg p-4 mb-4">
                  <h4 className="text-sm font-semibold text-gray-900 mb-2">Abstract</h4>
                  <p className="text-sm text-gray-700 leading-relaxed">
                    {pub.abstract}
                  </p>
                </div>
                
                <div className="flex flex-wrap gap-2">
                  {pub.keywords.map((keyword, keyIndex) => (
                    <span
                      key={keyIndex}
                      className="inline-flex items-center px-2 py-1 rounded-md text-xs font-medium bg-blue-100 text-blue-800"
                    >
                      {keyword}
                    </span>
                  ))}
                </div>
              </motion.div>
            ))}
          </motion.div>
        )}

        {activeTab === 'impact' && (
          <motion.div
            key="impact"
            initial={{ opacity: 0, y: 20 }}
            animate={{ opacity: 1, y: 0 }}
            exit={{ opacity: 0, y: -20 }}
            transition={{ duration: 0.5 }}
            className="grid md:grid-cols-3 gap-8 mb-16"
          >
            {impactMetrics.map((category, index) => (
              <motion.div
                key={category.label}
                initial={{ opacity: 0, y: 30 }}
                animate={{ opacity: 1, y: 0 }}
                transition={{ duration: 0.6, delay: index * 0.2 }}
                className="card p-6"
              >
                <h3 className="text-xl font-semibold text-gray-900 mb-4">
                  {category.label}
                </h3>
                <div className="space-y-3">
                  {category.items.map((item, itemIndex) => (
                    <div key={itemIndex} className="flex items-start space-x-3">
                      <div className="w-2 h-2 bg-primary-500 rounded-full mt-2 flex-shrink-0" />
                      <span className="text-gray-700 text-sm leading-relaxed">{item}</span>
                    </div>
                  ))}
                </div>
              </motion.div>
            ))}
          </motion.div>
        )}
      </AnimatePresence>

      {/* Future Directions */}
      <motion.div
        initial={{ opacity: 0, y: 40 }}
        whileInView={{ opacity: 1, y: 0 }}
        transition={{ duration: 0.8, delay: 0.6 }}
        className="card p-8 bg-gradient-to-br from-primary-50 to-purple-50 border border-primary-100"
      >
        <div className="text-center mb-8">
          <h3 className="text-2xl font-bold text-gray-900 mb-4">
            Future Research Directions
          </h3>
          <p className="text-gray-600 max-w-2xl mx-auto">
            Building on Phase 1 success, our roadmap targets advanced architectures and large-scale deployment
          </p>
        </div>

        <div className="grid md:grid-cols-2 lg:grid-cols-4 gap-6">
          {[
            {
              title: 'Vision Transformers',
              description: 'Integration of ViT architectures for enhanced image understanding',
              icon: '🔮'
            },
            {
              title: 'Large-Scale Training',
              description: 'Full CelebA dataset (202K+ samples) with distributed training',
              icon: '📈'
            },
            {
              title: 'Foundation Models',
              description: 'Integration with GPT and CLIP for enhanced multimodal reasoning',
              icon: '🧠'
            },
            {
              title: 'Production API',
              description: 'Real-time inference system with scalable cloud deployment',
              icon: '🚀'
            }
          ].map((direction, index) => (
            <motion.div
              key={direction.title}
              initial={{ opacity: 0, y: 20 }}
              whileInView={{ opacity: 1, y: 0 }}
              transition={{ duration: 0.6, delay: 0.6 + index * 0.1 }}
              className="text-center"
            >
              <div className="text-4xl mb-4">{direction.icon}</div>
              <h4 className="text-lg font-semibold text-gray-900 mb-2">
                {direction.title}
              </h4>
              <p className="text-gray-600 text-sm">
                {direction.description}
              </p>
            </motion.div>
          ))}
        </div>
      </motion.div>
    </div>
  )
}
