'use client'

import { useState } from 'react'
import { motion } from 'framer-motion'
import { 
  Zap, 
  Loader2,
  RotateCcw,
  ExternalLink,
  Maximize2,
  Minimize2
} from 'lucide-react'

export default function PredictionInterfaceIframe() {
  const [isLoading, setIsLoading] = useState(true)
  const [isExpanded, setIsExpanded] = useState(false)
  const [key, setKey] = useState(0) // For forcing iframe reload

  const handleIframeLoad = () => {
    setIsLoading(false)
  }

  const handleRefresh = () => {
    setKey(prev => prev + 1)
    setIsLoading(true)
  }

  const toggleExpanded = () => {
    setIsExpanded(!isExpanded)
  }

  const openInNewTab = () => {
    window.open('https://nasark-multimodal-sentiment-demo.hf.space/', '_blank')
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
        <div className="inline-flex items-center px-4 py-2 bg-gradient-to-r from-primary-100 to-purple-100 rounded-full mb-6">
          <Zap className="w-5 h-5 text-primary-600 mr-2" />
          <span className="text-primary-700 font-medium">Live AI Demo</span>
        </div>
        
        <h2 className="text-4xl md:text-5xl font-bold text-gray-900 mb-6">
          Try Our Models Live
        </h2>
        
        <p className="text-xl text-gray-600 max-w-3xl mx-auto">
          Test our advanced multimodal sentiment analysis models with your own text and images. 
          Experience the power of AI that understands both language and visual cues.
        </p>
      </motion.div>

      {/* Controls Bar */}
      <motion.div
        initial={{ opacity: 0, y: 20 }}
        whileInView={{ opacity: 1, y: 0 }}
        transition={{ duration: 0.6 }}
        className="flex flex-col sm:flex-row justify-between items-center mb-6 p-4 bg-white rounded-xl shadow-sm border border-gray-200 gap-4 sm:gap-0"
      >
        <div className="flex items-center space-x-3">
          <div className="flex items-center space-x-2">
            <div className="w-3 h-3 rounded-full bg-red-400"></div>
            <div className="w-3 h-3 rounded-full bg-yellow-400"></div>
            <div className="w-3 h-3 rounded-full bg-green-400"></div>
          </div>
          <span className="text-sm sm:text-sm text-gray-600 font-medium hidden sm:inline">Multimodal Sentiment Analysis</span>
        </div>
        
        <div className="flex items-center space-x-1 sm:space-x-2">
          <button
            onClick={handleRefresh}
            className="p-2 text-gray-600 hover:text-gray-800 hover:bg-gray-100 rounded-lg transition-colors"
            title="Refresh Interface"
          >
            <RotateCcw className="w-4 h-4" />
          </button>
          
          <button
            onClick={toggleExpanded}
            className="p-2 text-gray-600 hover:text-gray-800 hover:bg-gray-100 rounded-lg transition-colors"
            title={isExpanded ? "Minimize" : "Expand"}
          >
            {isExpanded ? <Minimize2 className="w-4 h-4" /> : <Maximize2 className="w-4 h-4" />}
          </button>
          
          <button
            onClick={openInNewTab}
            className="p-2 text-gray-600 hover:text-gray-800 hover:bg-gray-100 rounded-lg transition-colors"
            title="Open in New Tab"
          >
            <ExternalLink className="w-4 h-4" />
          </button>
        </div>
      </motion.div>

      {/* Iframe Container */}
      <motion.div
        initial={{ opacity: 0, y: 30 }}
        whileInView={{ opacity: 1, y: 0 }}
        transition={{ duration: 0.8, delay: 0.2 }}
        className={`relative bg-white rounded-xl shadow-lg border border-gray-200 overflow-hidden transition-all duration-300 ${
          isExpanded ? 'fixed inset-4 z-50' : 'min-h-[1750px] sm:min-h-[1750px] lg:min-h-[1800px] xl:min-h-[1800px]'
        }`}
      >
        {/* Loading Overlay */}
        {isLoading && (
          <div className="absolute inset-0 bg-white bg-opacity-95 flex items-center justify-center z-10">
            <div className="flex flex-col items-center space-y-4">
              <Loader2 className="w-8 h-8 animate-spin text-primary-600" />
              <div className="text-gray-600 font-medium">Loading AI Interface...</div>
              <div className="text-sm text-gray-500">Connecting to HuggingFace Space</div>
            </div>
          </div>
        )}

        {/* Iframe */}
        <iframe
          key={key}
          src="https://nasark-multimodal-sentiment-demo.hf.space/"
          className={`w-full border-0 ${
            isExpanded ? 'h-full' : 'h-[1750px] sm:h-[1750px] lg:h-[1500px] xl:h-[1800px]'
          }`}
          onLoad={handleIframeLoad}
          allow="camera; microphone; clipboard-read; clipboard-write"
          sandbox="allow-scripts allow-same-origin allow-forms allow-popups allow-popups-to-escape-sandbox"
          title="Multimodal Sentiment Analysis Demo"
        />

        {/* Expanded Mode Close Button */}
        {isExpanded && (
          <button
            onClick={toggleExpanded}
            className="absolute top-4 right-4 z-20 p-3 bg-black bg-opacity-20 text-white hover:bg-opacity-30 rounded-full transition-all duration-200"
          >
            <Minimize2 className="w-6 h-6" />
          </button>
        )}
      </motion.div>

      {/* Information Card */}
      <motion.div
        initial={{ opacity: 0, y: 20 }}
        whileInView={{ opacity: 1, y: 0 }}
        transition={{ duration: 0.6, delay: 0.4 }}
        className="mt-8 p-4 sm:p-6 bg-gradient-to-r from-blue-50 to-indigo-50 rounded-xl border border-blue-200"
      >
        <div className="flex flex-col sm:flex-row items-start space-y-4 sm:space-y-0 sm:space-x-4">
          <div className="flex-shrink-0">
            <div className="w-10 h-10 bg-blue-100 rounded-full flex items-center justify-center">
              <Zap className="w-5 h-5 text-blue-600" />
            </div>
          </div>
          <div className="flex-1">
            <h3 className="text-lg sm:text-xl font-semibold text-gray-900 mb-2">
              Interactive AI Demo
            </h3>
            <p className="text-sm sm:text-base text-gray-600 mb-4">
              This interface is powered by our actual trained models hosted on HuggingFace Spaces. 
              You can test multiple model variants including our best-performing Two-Stage model 
              with 90.86% accuracy.
            </p>
            <div className="flex flex-wrap gap-2">
              <span className="inline-flex items-center px-3 py-1 bg-blue-100 text-blue-800 text-sm font-medium rounded-full">
                5 Model Variants
              </span>
              <span className="inline-flex items-center px-3 py-1 bg-green-100 text-green-800 text-sm font-medium rounded-full">
                90.86% Best Accuracy
              </span>
              <span className="inline-flex items-center px-3 py-1 bg-purple-100 text-purple-800 text-sm font-medium rounded-full">
                Multimodal Analysis
              </span>
            </div>
          </div>
        </div>
      </motion.div>
    </div>
  )
}
