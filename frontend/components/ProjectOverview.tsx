'use client'

import { motion } from 'framer-motion'
import { 
  Cpu, 
  Database, 
  Layers, 
  Zap, 
  Users, 
  Globe, 
  Code2,
  BookOpen,
  Award,
  Calendar,
  Target,
  TrendingUp
} from 'lucide-react'

const projectStats = [
  { label: 'Dataset Samples', value: '879', description: 'Balanced CelebA subset' },
  { label: 'Training Time', value: '19 min', description: 'All 5 models on Tesla T4' },
  { label: 'Model Variants', value: '5', description: 'Different fusion strategies' },
  { label: 'Parameters', value: '97M', description: 'Largest model size' },
]

const techStack = [
  {
    category: 'Deep Learning',
    icon: Cpu,
    items: ['PyTorch 2.0+', 'DistilBERT', 'ResNet50', 'Mixed Precision']
  },
  {
    category: 'Data Processing',
    icon: Database,
    items: ['CelebA Dataset', 'Face Detection', 'Text Preprocessing', 'Balanced Sampling']
  },
  {
    category: 'Architecture',
    icon: Layers,
    items: ['Attention Mechanisms', 'Gating Networks', 'Two-Stage Training', 'Cross-Modal Fusion']
  },
  {
    category: 'Deployment',
    icon: Globe,
    items: ['Google Colab', 'Hugging Face', 'Next.js', 'Vercel']
  }
]

const timeline = [
  {
    phase: 'Phase 1, Run 1',
    status: 'completed',
    date: 'Oct 2025',
    title: 'Foundation & Baseline',
    description: 'Implemented 5 model variants, achieved 90%+ accuracy, established evaluation framework',
    achievements: ['Research paper complete', 'Demo interface live', 'Models trained & evaluated']
  },
  {
    phase: 'Phase 1, Run 2',
    status: 'planning',
    date: 'Nov 2025',
    title: 'Optimization & Refinement',
    description: 'Hyperparameter tuning, architecture improvements, expanded dataset',
    achievements: ['Grid search optimization', 'Gating mechanism fixes', 'Performance improvements']
  },
  {
    phase: 'Phase 2',
    status: 'future',
    date: 'Q1 2026',
    title: 'Scale & Production',
    description: 'Full CelebA dataset, Vision Transformers, real-time deployment',
    achievements: ['202K+ samples', 'Production API', 'Advanced architectures']
  },
  {
    phase: 'Phase 3',
    status: 'future',
    date: 'Q2 2026',
    title: 'Multi-Dataset & Generalization',
    description: 'Cross-dataset evaluation, domain adaptation, foundation model integration',
    achievements: ['Multi-domain models', 'Transfer learning', 'Commercial deployment']
  }
]

export default function ProjectOverview() {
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
          <BookOpen className="w-5 h-5 text-primary-600 mr-2" />
          <span className="text-primary-700 font-medium">Project Overview</span>
        </div>
        
        <h2 className="text-4xl md:text-5xl font-bold text-gray-900 mb-6">
          Advanced Research Implementation
        </h2>
        
        <p className="text-xl text-gray-600 max-w-3xl mx-auto">
          A comprehensive multimodal AI system that combines cutting-edge natural language processing 
          with computer vision to understand sentiment from both text and visual content.
        </p>
      </motion.div>

      {/* Project Stats */}
      <motion.div
        initial={{ opacity: 0, y: 40 }}
        whileInView={{ opacity: 1, y: 0 }}
        transition={{ duration: 0.8, delay: 0.2 }}
        className="grid grid-cols-2 md:grid-cols-4 gap-6 mb-16"
      >
        {projectStats.map((stat, index) => (
          <motion.div
            key={stat.label}
            initial={{ opacity: 0, y: 20 }}
            whileInView={{ opacity: 1, y: 0 }}
            transition={{ duration: 0.6, delay: 0.3 + index * 0.1 }}
            className="text-center"
          >
            <div className="text-3xl md:text-4xl font-bold text-primary-600 mb-2">
              {stat.value}
            </div>
            <div className="text-lg font-semibold text-gray-900 mb-1">
              {stat.label}
            </div>
            <div className="text-sm text-gray-600">
              {stat.description}
            </div>
          </motion.div>
        ))}
      </motion.div>

      {/* Technical Architecture */}
      <motion.div
        initial={{ opacity: 0, y: 40 }}
        whileInView={{ opacity: 1, y: 0 }}
        transition={{ duration: 0.8, delay: 0.4 }}
        className="mb-16"
      >
        <div className="text-center mb-12">
          <h3 className="text-3xl font-bold text-gray-900 mb-4">
            Technical Architecture
          </h3>
          <p className="text-lg text-gray-600 max-w-2xl mx-auto">
            Built with modern AI frameworks and deployed on scalable cloud infrastructure
          </p>
        </div>

        <div className="grid md:grid-cols-2 lg:grid-cols-4 gap-6">
          {techStack.map((category, index) => (
            <motion.div
              key={category.category}
              initial={{ opacity: 0, y: 30 }}
              whileInView={{ opacity: 1, y: 0 }}
              transition={{ duration: 0.6, delay: 0.4 + index * 0.1 }}
              className="card p-6 hover:shadow-lg transition-all duration-300"
            >
              <div className="flex items-center mb-4">
                <div className="inline-flex items-center justify-center w-12 h-12 bg-primary-100 rounded-xl mr-3">
                  <category.icon className="w-6 h-6 text-primary-600" />
                </div>
                <h4 className="text-lg font-semibold text-gray-900">
                  {category.category}
                </h4>
              </div>
              
              <div className="space-y-2">
                {category.items.map((item, itemIndex) => (
                  <div key={itemIndex} className="flex items-center space-x-2">
                    <div className="w-1.5 h-1.5 bg-primary-400 rounded-full flex-shrink-0" />
                    <span className="text-sm text-gray-700">{item}</span>
                  </div>
                ))}
              </div>
            </motion.div>
          ))}
        </div>
      </motion.div>

      {/* Development Timeline */}
      <motion.div
        initial={{ opacity: 0, y: 40 }}
        whileInView={{ opacity: 1, y: 0 }}
        transition={{ duration: 0.8, delay: 0.6 }}
        className="mb-16"
      >
        <div className="text-center mb-12">
          <h3 className="text-3xl font-bold text-gray-900 mb-4">
            Development Roadmap
          </h3>
          <p className="text-lg text-gray-600 max-w-2xl mx-auto">
            Our comprehensive three-phase approach from research prototype to production deployment
          </p>
        </div>

        <div className="relative">
          {/* Timeline Line */}
          <div className="absolute left-8 md:left-1/2 top-0 bottom-0 w-0.5 bg-gray-200 transform md:-translate-x-0.5" />

          <div className="space-y-12">
            {timeline.map((item, index) => (
              <motion.div
                key={item.phase}
                initial={{ opacity: 0, x: index % 2 === 0 ? -30 : 30 }}
                whileInView={{ opacity: 1, x: 0 }}
                transition={{ duration: 0.6, delay: 0.6 + index * 0.2 }}
                className={`relative flex items-center ${
                  index % 2 === 0 ? 'md:flex-row' : 'md:flex-row-reverse'
                }`}
              >
                {/* Timeline Dot */}
                <div className={`absolute left-8 md:left-1/2 w-4 h-4 rounded-full transform md:-translate-x-2 z-10 ${
                  item.status === 'completed' ? 'bg-green-500' :
                  item.status === 'planning' ? 'bg-yellow-500' :
                  'bg-gray-300'
                }`} />

                {/* Content Card */}
                <div className={`w-full md:w-5/12 ${
                  index % 2 === 0 ? 'md:mr-auto md:pr-8' : 'md:ml-auto md:pl-8'
                } ml-16 md:ml-0`}>
                  <div className="card p-6">
                    <div className="flex items-center justify-between mb-3">
                      <span className={`inline-flex items-center px-3 py-1 rounded-full text-xs font-medium ${
                        item.status === 'completed' ? 'bg-green-100 text-green-800' :
                        item.status === 'planning' ? 'bg-yellow-100 text-yellow-800' :
                        'bg-gray-100 text-gray-800'
                      }`}>
                        {item.status === 'completed' && <Award className="w-3 h-3 mr-1" />}
                        {item.status === 'planning' && <Target className="w-3 h-3 mr-1" />}
                        {item.status === 'future' && <TrendingUp className="w-3 h-3 mr-1" />}
                        {item.phase}
                      </span>
                      <span className="text-sm text-gray-500 flex items-center">
                        <Calendar className="w-4 h-4 mr-1" />
                        {item.date}
                      </span>
                    </div>
                    
                    <h4 className="text-xl font-semibold text-gray-900 mb-2">
                      {item.title}
                    </h4>
                    
                    <p className="text-gray-600 mb-4">
                      {item.description}
                    </p>
                    
                    <div className="space-y-2">
                      {item.achievements.map((achievement, achIndex) => (
                        <div key={achIndex} className="flex items-center space-x-2">
                          <div className={`w-1.5 h-1.5 rounded-full flex-shrink-0 ${
                            item.status === 'completed' ? 'bg-green-500' :
                            item.status === 'planning' ? 'bg-yellow-500' :
                            'bg-gray-400'
                          }`} />
                          <span className="text-sm text-gray-700">{achievement}</span>
                        </div>
                      ))}
                    </div>
                  </div>
                </div>
              </motion.div>
            ))}
          </div>
        </div>
      </motion.div>

      {/* Key Innovation Highlights */}
      <motion.div
        initial={{ opacity: 0, y: 40 }}
        whileInView={{ opacity: 1, y: 0 }}
        transition={{ duration: 0.8, delay: 0.8 }}
        className="card p-8 bg-gradient-to-br from-primary-50 to-purple-50 border border-primary-100"
      >
        <div className="text-center mb-8">
          <h3 className="text-2xl font-bold text-gray-900 mb-4">
            Key Innovations
          </h3>
          <p className="text-gray-600 max-w-2xl mx-auto">
            Novel contributions that advance the state-of-the-art in multimodal sentiment analysis
          </p>
        </div>

        <div className="grid md:grid-cols-3 gap-6">
          {[
            {
              title: 'Face-Aware Gating',
              description: 'Dynamic modality weighting based on facial feature presence and confidence',
              icon: '🎭'
            },
            {
              title: 'Two-Stage Learning',
              description: 'Progressive training strategy: text-only foundation → multimodal fusion',
              icon: '🧠'
            },
            {
              title: 'Attention Fusion',
              description: 'Cross-modal attention mechanisms for enhanced text-image understanding',
              icon: '⚡'
            }
          ].map((innovation, index) => (
            <motion.div
              key={innovation.title}
              initial={{ opacity: 0, y: 20 }}
              whileInView={{ opacity: 1, y: 0 }}
              transition={{ duration: 0.6, delay: 0.8 + index * 0.1 }}
              className="text-center"
            >
              <div className="text-4xl mb-4">{innovation.icon}</div>
              <h4 className="text-lg font-semibold text-gray-900 mb-2">
                {innovation.title}
              </h4>
              <p className="text-gray-600 text-sm">
                {innovation.description}
              </p>
            </motion.div>
          ))}
        </div>
      </motion.div>
    </div>
  )
}
