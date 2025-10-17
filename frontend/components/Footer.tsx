'use client'

import { motion } from 'framer-motion'
import { 
  Brain, 
  Github, 
  Mail, 
  ExternalLink,
  Heart,
  Linkedin,
  Twitter,
  FileText,
  Code2,
  Database,
  Zap
} from 'lucide-react'

const footerLinks = {
  project: [
    { name: 'Research Paper', href: '#research', internal: true },
    { name: 'Model Comparison', href: '#models', internal: true },
    { name: 'Live Demo', href: '#demo', internal: true },
    { name: 'GitHub Repository', href: 'https://github.com/your-username/multimodal-sentiment-analysis', external: true }
  ],
  resources: [
    { name: 'Documentation', href: '/docs', internal: true },
    { name: 'API Reference', href: '/api-docs', internal: true },
    { name: 'Dataset Info', href: '/dataset', internal: true },
    { name: 'Model Weights', href: 'https://huggingface.co/your-username', external: true }
  ],
  technical: [
    { name: 'PyTorch Implementation', href: 'https://github.com/your-username/multimodal-sentiment-analysis/tree/main/src', external: true },
    { name: 'Training Scripts', href: 'https://github.com/your-username/multimodal-sentiment-analysis/blob/main/train_celeba_colab.py', external: true },
    { name: 'Evaluation Metrics', href: 'https://github.com/your-username/multimodal-sentiment-analysis/tree/main/celeba_training_output', external: true },
    { name: 'Colab Notebooks', href: 'https://colab.research.google.com/', external: true }
  ]
}

const achievements = [
  { metric: '90.86%', label: 'Best Accuracy' },
  { metric: '0.902', label: 'F1-Score' },
  { metric: '5 Models', label: 'Architectures' },
  { metric: '19 min', label: 'Training Time' }
]

export default function Footer() {
  const currentYear = new Date().getFullYear()

  const scrollToSection = (href: string) => {
    const element = document.querySelector(href)
    if (element) {
      element.scrollIntoView({ 
        behavior: 'smooth',
        block: 'start' 
      })
    }
  }

  return (
    <footer className="bg-gray-900 text-white">
      {/* Main Footer Content */}
      <div className="max-w-7xl mx-auto px-4 sm:px-6 lg:px-8 py-16">
        <div className="grid grid-cols-1 md:grid-cols-2 lg:grid-cols-5 gap-12">
          {/* Brand Section */}
          <div className="lg:col-span-2">
            <motion.div
              initial={{ opacity: 0, y: 20 }}
              whileInView={{ opacity: 1, y: 0 }}
              transition={{ duration: 0.6 }}
              className="space-y-6"
            >
              {/* Logo */}
              <div className="flex items-center">
                <div>
                  <h3 className="text-2xl font-bold">
                    <span className="text-white">Mood</span><span className="text-primary-400">Lens</span>
                  </h3>
                  <p className="text-sm text-gray-400">AI-Powered Emotional Intelligence</p>
                </div>
              </div>

              {/* Description */}
              <p className="text-gray-300 leading-relaxed max-w-md">
                Advanced multimodal sentiment analysis using cutting-edge attention mechanisms 
                and face-aware processing. Phase 1, Run 1 demonstrates state-of-the-art performance 
                with 90%+ accuracy across five different fusion architectures.
              </p>

              {/* Achievement Stats */}
              <div className="grid grid-cols-2 gap-4">
                {achievements.map((achievement, index) => (
                  <motion.div
                    key={achievement.label}
                    initial={{ opacity: 0, y: 20 }}
                    whileInView={{ opacity: 1, y: 0 }}
                    transition={{ duration: 0.6, delay: index * 0.1 }}
                    className="text-center p-3 bg-gray-800 rounded-lg"
                  >
                    <div className="text-xl font-bold text-primary-400">
                      {achievement.metric}
                    </div>
                    <div className="text-xs text-gray-400">
                      {achievement.label}
                    </div>
                  </motion.div>
                ))}
              </div>

              {/* Social Links */}
              <div className="flex space-x-4">
                <motion.a
                  href="https://github.com/your-username"
                  target="_blank"
                  rel="noopener noreferrer"
                  className="p-2 bg-gray-800 rounded-lg hover:bg-gray-700 transition-colors duration-200"
                  whileHover={{ scale: 1.1 }}
                  whileTap={{ scale: 0.9 }}
                >
                  <Github className="w-5 h-5" />
                </motion.a>
                <motion.a
                  href="https://linkedin.com/in/your-profile"
                  target="_blank"
                  rel="noopener noreferrer"
                  className="p-2 bg-gray-800 rounded-lg hover:bg-gray-700 transition-colors duration-200"
                  whileHover={{ scale: 1.1 }}
                  whileTap={{ scale: 0.9 }}
                >
                  <Linkedin className="w-5 h-5" />
                </motion.a>
                <motion.a
                  href="mailto:your-email@example.com"
                  className="p-2 bg-gray-800 rounded-lg hover:bg-gray-700 transition-colors duration-200"
                  whileHover={{ scale: 1.1 }}
                  whileTap={{ scale: 0.9 }}
                >
                  <Mail className="w-5 h-5" />
                </motion.a>
              </div>
            </motion.div>
          </div>

          {/* Project Links */}
          <motion.div
            initial={{ opacity: 0, y: 20 }}
            whileInView={{ opacity: 1, y: 0 }}
            transition={{ duration: 0.6, delay: 0.1 }}
          >
            <h4 className="text-lg font-semibold mb-6 flex items-center">
              <FileText className="w-5 h-5 mr-2 text-primary-400" />
              Project
            </h4>
            <ul className="space-y-3">
              {footerLinks.project.map((link, index) => (
                <li key={link.name}>
                  {link.internal ? (
                    <button
                      onClick={() => scrollToSection(link.href)}
                      className="text-gray-300 hover:text-white transition-colors duration-200 text-sm flex items-center group"
                    >
                      {link.name}
                      <ExternalLink className="w-3 h-3 ml-1 opacity-0 group-hover:opacity-100 transition-opacity" />
                    </button>
                  ) : (
                    <a
                      href={link.href}
                      target="_blank"
                      rel="noopener noreferrer"
                      className="text-gray-300 hover:text-white transition-colors duration-200 text-sm flex items-center group"
                    >
                      {link.name}
                      <ExternalLink className="w-3 h-3 ml-1 opacity-0 group-hover:opacity-100 transition-opacity" />
                    </a>
                  )}
                </li>
              ))}
            </ul>
          </motion.div>

          {/* Resources Links */}
          <motion.div
            initial={{ opacity: 0, y: 20 }}
            whileInView={{ opacity: 1, y: 0 }}
            transition={{ duration: 0.6, delay: 0.2 }}
          >
            <h4 className="text-lg font-semibold mb-6 flex items-center">
              <Database className="w-5 h-5 mr-2 text-primary-400" />
              Resources
            </h4>
            <ul className="space-y-3">
              {footerLinks.resources.map((link, index) => (
                <li key={link.name}>
                  {link.internal ? (
                    <button
                      onClick={() => scrollToSection(link.href)}
                      className="text-gray-300 hover:text-white transition-colors duration-200 text-sm flex items-center group"
                    >
                      {link.name}
                      <ExternalLink className="w-3 h-3 ml-1 opacity-0 group-hover:opacity-100 transition-opacity" />
                    </button>
                  ) : (
                    <a
                      href={link.href}
                      target="_blank"
                      rel="noopener noreferrer"
                      className="text-gray-300 hover:text-white transition-colors duration-200 text-sm flex items-center group"
                    >
                      {link.name}
                      <ExternalLink className="w-3 h-3 ml-1 opacity-0 group-hover:opacity-100 transition-opacity" />
                    </a>
                  )}
                </li>
              ))}
            </ul>
          </motion.div>

          {/* Technical Links */}
          <motion.div
            initial={{ opacity: 0, y: 20 }}
            whileInView={{ opacity: 1, y: 0 }}
            transition={{ duration: 0.6, delay: 0.3 }}
          >
            <h4 className="text-lg font-semibold mb-6 flex items-center">
              <Code2 className="w-5 h-5 mr-2 text-primary-400" />
              Technical
            </h4>
            <ul className="space-y-3">
              {footerLinks.technical.map((link, index) => (
                <li key={link.name}>
                  <a
                    href={link.href}
                    target="_blank"
                    rel="noopener noreferrer"
                    className="text-gray-300 hover:text-white transition-colors duration-200 text-sm flex items-center group"
                  >
                    {link.name}
                    <ExternalLink className="w-3 h-3 ml-1 opacity-0 group-hover:opacity-100 transition-opacity" />
                  </a>
                </li>
              ))}
            </ul>
          </motion.div>
        </div>

        {/* Research Citation */}
        <motion.div
          initial={{ opacity: 0, y: 20 }}
          whileInView={{ opacity: 1, y: 0 }}
          transition={{ duration: 0.6, delay: 0.4 }}
          className="mt-12 pt-8 border-t border-gray-800"
        >
          <div className="bg-gray-800 rounded-xl p-6">
            <h4 className="text-lg font-semibold mb-4 flex items-center">
              <FileText className="w-5 h-5 mr-2 text-primary-400" />
              Citation
            </h4>
            <div className="bg-gray-900 rounded-lg p-4 font-mono text-sm text-gray-300 overflow-x-auto">
              <pre>
{`@article{novfal2025multimodal,
  title={Multimodal Sentiment Analysis with Advanced Attention Fusion and Face-Aware Processing},
  author={Novfal, Rasith S},
  journal={Technical Report - Phase 1, Run 1},
  year={2025},
  month={October},
  note={Available at: https://your-domain.com}
}`}
              </pre>
            </div>
            <button
              onClick={() => {
                navigator.clipboard.writeText(`@article{novfal2025multimodal,
  title={Multimodal Sentiment Analysis with Advanced Attention Fusion and Face-Aware Processing},
  author={Novfal, Rasith S},
  journal={Technical Report - Phase 1, Run 1},
  year={2025},
  month={October},
  note={Available at: https://your-domain.com}
}`)
                // Would need toast notification here
              }}
              className="mt-3 text-primary-400 hover:text-primary-300 text-sm flex items-center transition-colors duration-200"
            >
              <Code2 className="w-4 h-4 mr-1" />
              Copy Citation
            </button>
          </div>
        </motion.div>
      </div>

      {/* Bottom Bar */}
      <div className="border-t border-gray-800">
        <div className="max-w-7xl mx-auto px-4 sm:px-6 lg:px-8 py-6">
          <motion.div
            initial={{ opacity: 0 }}
            whileInView={{ opacity: 1 }}
            transition={{ duration: 0.6, delay: 0.5 }}
            className="flex flex-col md:flex-row items-center justify-between space-y-4 md:space-y-0"
          >
            {/* Copyright */}
            <div className="flex items-center space-x-2 text-sm text-gray-400">
              <span>© {currentYear} Rasith Novfal S. All rights reserved.</span>
              <span className="hidden md:inline">•</span>
              <span className="hidden md:inline">Made with</span>
              <Heart className="w-4 h-4 text-red-500 hidden md:inline" />
              <span className="hidden md:inline">for AI research</span>
            </div>

            {/* Tech Stack */}
            <div className="flex items-center space-x-4 text-sm text-gray-400">
              <span>Built with:</span>
              <div className="flex items-center space-x-2">
                <span className="flex items-center space-x-1">
                  <Code2 className="w-4 h-4" />
                  <span>Next.js</span>
                </span>
                <span>•</span>
                <span className="flex items-center space-x-1">
                  <Zap className="w-4 h-4" />
                  <span>PyTorch</span>
                </span>
                <span>•</span>
                <span className="flex items-center space-x-1">
                  <Brain className="w-4 h-4" />
                  <span>Transformers</span>
                </span>
              </div>
            </div>

            {/* Version */}
            <div className="text-sm text-gray-400">
              <span className="inline-flex items-center px-2 py-1 bg-gray-800 rounded-md">
                Phase 1, Run 1
              </span>
            </div>
          </motion.div>
        </div>
      </div>
    </footer>
  )
}
