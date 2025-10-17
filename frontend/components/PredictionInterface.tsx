// BACKUP: Original PredictionInterface component - replaced with iframe version
// This file is kept for reference purposes
'use client'

import { useState, useCallback } from 'react'
import { motion, AnimatePresence } from 'framer-motion'
// Note: API imports removed as this component is not used (replaced with iframe version)
import { useDropzone } from 'react-dropzone'
import { 
  Upload, 
  Image as ImageIcon, 
  MessageSquare, 
  Zap, 
  Loader2,
  AlertCircle,
  CheckCircle,
  RotateCcw,
  Download,
  Share2,
  Eye,
  Brain,
  TrendingUp,
  Smile,
  Meh,
  Frown
} from 'lucide-react'
import toast from 'react-hot-toast'

const models = [
  { id: 'two_stage', name: 'Two-Stage (Best)', accuracy: '90.86%', color: 'from-yellow-400 to-orange-500' },
  { id: 'with_attention', name: 'Cross-Modal Attention', accuracy: '90.86%', color: 'from-blue-400 to-indigo-500' },
  { id: 'full_enhanced', name: 'Full Enhanced', accuracy: '89.71%', color: 'from-purple-400 to-pink-500' },
  { id: 'basic_fusion', name: 'Basic Fusion', accuracy: '89.14%', color: 'from-green-400 to-emerald-500' },
  { id: 'with_gating', name: 'Gating Mechanism', accuracy: '87.43%', color: 'from-red-400 to-rose-500' }
]

const sentimentIcons = {
  negative: { icon: Frown, color: 'text-red-500', bg: 'bg-red-50', border: 'border-red-200' },
  neutral: { icon: Meh, color: 'text-yellow-500', bg: 'bg-yellow-50', border: 'border-yellow-200' },
  positive: { icon: Smile, color: 'text-green-500', bg: 'bg-green-50', border: 'border-green-200' }
}

interface PredictionResult {
  sentiment: 'positive' | 'negative' | 'neutral'
  confidence: number
  probabilities: {
    positive: number
    negative: number
    neutral: number
  }
  processingTime: number
  model: string
  features?: {
    textFeatures?: number[]
    imageFeatures?: number[]
    fusedFeatures?: number[]
  }
}

const mockPrediction = (text: string, hasImage: boolean, model: string): PredictionResult => {
  // Simulate API delay
  const delay = Math.random() * 1000 + 500

  // Mock sentiment analysis based on text content
  const positiveWords = ['good', 'great', 'excellent', 'amazing', 'wonderful', 'fantastic', 'love', 'happy', 'beautiful', 'smile']
  const negativeWords = ['bad', 'terrible', 'awful', 'hate', 'sad', 'angry', 'disgusting', 'horrible', 'frown', 'upset']
  
  const words = text.toLowerCase().split(' ')
  const posCount = words.filter(word => positiveWords.some(pw => word.includes(pw))).length
  const negCount = words.filter(word => negativeWords.some(nw => word.includes(nw))).length
  
  let sentiment: 'positive' | 'negative' | 'neutral'
  let probabilities: PredictionResult['probabilities']
  
  if (posCount > negCount) {
    sentiment = 'positive'
    probabilities = { 
      positive: 0.7 + Math.random() * 0.25, 
      negative: 0.05 + Math.random() * 0.15, 
      neutral: 0.1 + Math.random() * 0.2 
    }
  } else if (negCount > posCount) {
    sentiment = 'negative'
    probabilities = { 
      negative: 0.7 + Math.random() * 0.25, 
      positive: 0.05 + Math.random() * 0.15, 
      neutral: 0.1 + Math.random() * 0.2 
    }
  } else {
    sentiment = 'neutral'
    probabilities = { 
      neutral: 0.6 + Math.random() * 0.3, 
      positive: 0.15 + Math.random() * 0.2, 
      negative: 0.15 + Math.random() * 0.2 
    }
  }
  
  // Normalize probabilities
  const total = probabilities.positive + probabilities.negative + probabilities.neutral
  probabilities.positive /= total
  probabilities.negative /= total
  probabilities.neutral /= total
  
  return {
    sentiment,
    confidence: Math.max(probabilities.positive, probabilities.negative, probabilities.neutral),
    probabilities,
    processingTime: delay,
    model,
    features: hasImage ? {
      textFeatures: Array(100).fill(0).map(() => Math.random()),
      imageFeatures: Array(512).fill(0).map(() => Math.random()),
      fusedFeatures: Array(256).fill(0).map(() => Math.random())
    } : undefined
  }
}

export default function PredictionInterface() {
  const [selectedModel, setSelectedModel] = useState('two_stage')
  const [inputText, setInputText] = useState('')
  const [uploadedImage, setUploadedImage] = useState<File | null>(null)
  const [imagePreview, setImagePreview] = useState<string | null>(null)
  const [isLoading, setIsLoading] = useState(false)
  const [prediction, setPrediction] = useState<PredictionResult | null>(null)
  const [inputMode, setInputMode] = useState<'text' | 'image' | 'multimodal'>('multimodal')

  const onDrop = useCallback((acceptedFiles: File[]) => {
    const file = acceptedFiles[0]
    if (file) {
      setUploadedImage(file)
      
      // Create preview
      const reader = new FileReader()
      reader.onload = () => {
        setImagePreview(reader.result as string)
      }
      reader.readAsDataURL(file)
      
      toast.success('Image uploaded successfully!')
    }
  }, [])

  const { getRootProps, getInputProps, isDragActive } = useDropzone({
    onDrop,
    accept: {
      'image/*': ['.jpeg', '.jpg', '.png', '.webp', '.gif']
    },
    maxFiles: 1,
    maxSize: 10 * 1024 * 1024 // 10MB
  })

  // Test connection to proxy API
  const handleTestConnection = async () => {
    console.log('🔍 Testing proxy API connection...')
    
    try {
      // const result = await proxyApiClient.testConnection()
      const result = { connected: false, message: 'Component disabled' }
      console.log('📡 Connection test result:', result)
      
      if (result.connected) {
        toast.success(`✅ Connected to proxy API! ${result.message}`)
      } else {
        toast.error(`❌ Connection failed: ${result.message}`)
      }
    } catch (error: any) {
      console.error('Connection test error:', error)
      toast.error(`Connection test failed: ${error.message}`)
    }
  }

  // Comprehensive API endpoint testing
  const handleTestAllEndpoints = async () => {
    console.log('🧪 Running comprehensive API tests...')
    toast('Running comprehensive API tests... Check console for details')
    
    try {
      // Test connection first
      // await testAPI.testConnection()
      
      // Test all endpoints
      // const result = await testAPI.testEndpoints()
      const result = null
      
      if (result) {
        toast.success(`✅ Found working endpoint: ${result}`)
        console.log('🎉 Working endpoint found:', result)
      } else {
        toast.error('❌ Component disabled - using iframe version')
        console.log('💔 Component disabled - using iframe version')
      }
    } catch (error: any) {
      console.error('Comprehensive test error:', error)
      toast.error(`Test failed: ${error.message}`)
    }
  }

  const handlePredict = async () => {
    if (!inputText.trim() && !uploadedImage) {
      toast.error('Please provide text input or upload an image')
      return
    }

    if (inputMode === 'text' && !inputText.trim()) {
      toast.error('Please enter some text')
      return
    }

    if (inputMode === 'image' && !uploadedImage) {
      toast.error('Please upload an image')
      return
    }

    if (inputMode === 'multimodal' && (!inputText.trim() || !uploadedImage)) {
      toast.error('Please provide both text and image for multimodal analysis')
      return
    }

    setIsLoading(true)

    try {
      console.log('🚀 Making prediction request...')
      console.log('📋 Request details:', {
        text: inputText,
        model: selectedModel,
        hasImage: !!uploadedImage,
        mode: inputMode
      })
      
      // const result = await proxyApiClient.predict({
      //   text: inputText,
      //   image: uploadedImage || undefined,
      //   model: selectedModel,
      //   mode: inputMode
      // })
      const result = null // Component disabled - using iframe version
      
      console.log('✅ Prediction result:', result)
      console.log('🤖 Component disabled')
      
      setPrediction(result)
      toast.success('Prediction completed!')
    } catch (error: any) {
      // Show detailed error message to user
      const errorMessage = error.message || 'Prediction failed. Please try again.'
      toast.error(errorMessage)
      console.error('❌ Prediction error:', error)
      
      // Clear any previous results on error
      setPrediction(null)
    } finally {
      setIsLoading(false)
    }
  }

  const handleReset = () => {
    setInputText('')
    setUploadedImage(null)
    setImagePreview(null)
    setPrediction(null)
    toast.success('Interface reset')
  }

  const getConfidenceColor = (confidence: number) => {
    if (confidence >= 0.8) return 'text-green-600 bg-green-50'
    if (confidence >= 0.6) return 'text-yellow-600 bg-yellow-50'
    return 'text-red-600 bg-red-50'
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

      <div className="grid lg:grid-cols-2 gap-12">
        {/* Input Section */}
        <motion.div
          initial={{ opacity: 0, x: -30 }}
          whileInView={{ opacity: 1, x: 0 }}
          transition={{ duration: 0.8 }}
          className="space-y-6"
        >
          {/* Input Mode Selector */}
          <div className="card p-6">
            <h3 className="text-lg font-semibold text-gray-900 mb-4">Input Mode</h3>
            <div className="grid grid-cols-3 gap-3">
              {[
                { id: 'multimodal', label: 'Text + Image', icon: Brain },
                { id: 'text', label: 'Text Only', icon: MessageSquare },
                { id: 'image', label: 'Image Only', icon: ImageIcon }
              ].map((mode) => (
                <button
                  key={mode.id}
                  onClick={() => setInputMode(mode.id as any)}
                  className={`flex flex-col items-center p-4 rounded-xl transition-all duration-200 ${
                    inputMode === mode.id
                      ? 'bg-primary-600 text-white shadow-md'
                      : 'bg-gray-50 text-gray-600 hover:bg-gray-100'
                  }`}
                >
                  <mode.icon className="w-6 h-6 mb-2" />
                  <span className="text-sm font-medium">{mode.label}</span>
                </button>
              ))}
            </div>
          </div>

          {/* Model Selector */}
          <div className="card p-6">
            <h3 className="text-lg font-semibold text-gray-900 mb-4">Select Model</h3>
            <div className="space-y-3">
              {models.map((model) => (
                <button
                  key={model.id}
                  onClick={() => setSelectedModel(model.id)}
                  className={`w-full flex items-center justify-between p-4 rounded-xl transition-all duration-200 ${
                    selectedModel === model.id
                      ? 'bg-primary-50 border-2 border-primary-200'
                      : 'bg-gray-50 border-2 border-transparent hover:bg-gray-100'
                  }`}
                >
                  <div className="flex items-center space-x-3">
                    <div className={`w-3 h-3 rounded-full bg-gradient-to-r ${model.color}`} />
                    <div className="text-left">
                      <div className="font-medium text-gray-900">{model.name}</div>
                      <div className="text-sm text-gray-600">Accuracy: {model.accuracy}</div>
                    </div>
                  </div>
                  {selectedModel === model.id && (
                    <CheckCircle className="w-5 h-5 text-primary-600" />
                  )}
                </button>
              ))}
            </div>
          </div>

          {/* Text Input */}
          {(inputMode === 'text' || inputMode === 'multimodal') && (
            <div className="card p-6">
              <h3 className="text-lg font-semibold text-gray-900 mb-4 flex items-center">
                <MessageSquare className="w-5 h-5 mr-2" />
                Text Input
              </h3>
              <textarea
                value={inputText}
                onChange={(e) => setInputText(e.target.value)}
                placeholder="Enter your text here... (e.g., 'I love this beautiful sunset!')"
                className="w-full h-32 px-4 py-3 border border-gray-300 rounded-xl focus:ring-2 focus:ring-primary-500 focus:border-primary-500 resize-none"
                maxLength={500}
              />
              <div className="flex justify-between items-center mt-2">
                <span className="text-sm text-gray-500">
                  {inputText.length}/500 characters
                </span>
                <button
                  onClick={() => setInputText('')}
                  className="text-sm text-gray-500 hover:text-gray-700"
                >
                  Clear
                </button>
              </div>
            </div>
          )}

          {/* Image Upload */}
          {(inputMode === 'image' || inputMode === 'multimodal') && (
            <div className="card p-6">
              <h3 className="text-lg font-semibold text-gray-900 mb-4 flex items-center">
                <ImageIcon className="w-5 h-5 mr-2" />
                Image Input
              </h3>
              
              {!imagePreview ? (
                <div
                  {...getRootProps()}
                  className={`border-2 border-dashed rounded-xl p-8 text-center cursor-pointer transition-all duration-200 ${
                    isDragActive
                      ? 'border-primary-400 bg-primary-50'
                      : 'border-gray-300 hover:border-gray-400 hover:bg-gray-50'
                  }`}
                >
                  <input {...getInputProps()} />
                  <Upload className="w-12 h-12 text-gray-400 mx-auto mb-4" />
                  <p className="text-gray-600 font-medium mb-2">
                    {isDragActive ? 'Drop image here...' : 'Upload an image'}
                  </p>
                  <p className="text-sm text-gray-500">
                    Drag & drop or click to select (max 10MB)
                  </p>
                </div>
              ) : (
                <div className="relative">
                  <img
                    src={imagePreview}
                    alt="Uploaded preview"
                    className="w-full h-48 object-cover rounded-xl"
                  />
                  <button
                    onClick={() => {
                      setUploadedImage(null)
                      setImagePreview(null)
                    }}
                    className="absolute top-2 right-2 p-2 bg-white rounded-full shadow-md hover:bg-gray-100 transition-colors"
                  >
                    <RotateCcw className="w-4 h-4 text-gray-600" />
                  </button>
                </div>
              )}
            </div>
          )}

          {/* Action Buttons */}
          <div className="flex space-x-4">
            <button
              onClick={handlePredict}
              disabled={isLoading}
              className="flex-1 btn-primary text-lg py-4 flex items-center justify-center space-x-2"
            >
              {isLoading ? (
                <>
                  <Loader2 className="w-5 h-5 animate-spin" />
                  <span>Analyzing...</span>
                </>
              ) : (
                <>
                  <Zap className="w-5 h-5" />
                  <span>Predict Sentiment</span>
                </>
              )}
            </button>

            <button
              onClick={handleTestConnection}
              className="btn-secondary px-4 py-4"
              title="Test Backend Connection"
            >
              🔍 Test
            </button>

            <button
              onClick={handleTestAllEndpoints}
              className="btn-secondary px-4 py-4"
              title="Test All API Endpoints"
            >
              🧪 Debug
            </button>

            <button
              onClick={handleReset}
              className="btn-secondary px-6 py-4"
            >
              <RotateCcw className="w-5 h-5" />
            </button>
          </div>
        </motion.div>

        {/* Results Section */}
        <motion.div
          initial={{ opacity: 0, x: 30 }}
          whileInView={{ opacity: 1, x: 0 }}
          transition={{ duration: 0.8, delay: 0.2 }}
          className="space-y-6"
        >
          <AnimatePresence>
            {prediction ? (
              <motion.div
                initial={{ opacity: 0, y: 30 }}
                animate={{ opacity: 1, y: 0 }}
                exit={{ opacity: 0, y: -30 }}
                className="space-y-6"
              >
                {/* Main Result */}
                <div className="card p-8 text-center">
                  <div className={`inline-flex items-center justify-center w-20 h-20 rounded-full mb-6 ${
                    sentimentIcons[prediction.sentiment].bg
                  } ${sentimentIcons[prediction.sentiment].border} border-2`}>
                    {(() => {
                      const IconComponent = sentimentIcons[prediction.sentiment].icon
                      return <IconComponent className={`w-10 h-10 ${sentimentIcons[prediction.sentiment].color}`} />
                    })()}
                  </div>
                  
                  <h3 className="text-3xl font-bold text-gray-900 mb-2 capitalize">
                    {prediction.sentiment}
                  </h3>
                  
                  <div className={`inline-flex items-center px-4 py-2 rounded-full text-sm font-medium ${
                    getConfidenceColor(prediction.confidence)
                  }`}>
                    <TrendingUp className="w-4 h-4 mr-2" />
                    {(prediction.confidence * 100).toFixed(1)}% Confidence
                  </div>
                </div>

                {/* Probability Breakdown */}
                <div className="card p-6">
                  <h4 className="text-lg font-semibold text-gray-900 mb-4">Probability Distribution</h4>
                  <div className="space-y-4">
                    {Object.entries(prediction.probabilities).map(([sentiment, prob]) => (
                      <div key={sentiment} className="flex items-center space-x-3">
                        <div className="w-20 text-sm font-medium text-gray-700 capitalize">
                          {sentiment}
                        </div>
                        <div className="flex-1 bg-gray-200 rounded-full h-3">
                          <motion.div
                            initial={{ width: 0 }}
                            animate={{ width: `${prob * 100}%` }}
                            transition={{ duration: 1, delay: 0.5 }}
                            className={`h-3 rounded-full bg-gradient-to-r ${
                              sentiment === 'positive' ? 'from-green-400 to-green-500' :
                              sentiment === 'negative' ? 'from-red-400 to-red-500' :
                              'from-yellow-400 to-yellow-500'
                            }`}
                          />
                        </div>
                        <div className="w-16 text-sm font-medium text-gray-900 text-right">
                          {(prob * 100).toFixed(1)}%
                        </div>
                      </div>
                    ))}
                  </div>
                </div>

                {/* Model Info */}
                <div className="card p-6">
                  <h4 className="text-lg font-semibold text-gray-900 mb-4">Analysis Details</h4>
                  <div className="grid grid-cols-2 gap-4 text-sm">
                    <div>
                      <span className="text-gray-600">Model Used:</span>
                      <div className="font-medium text-gray-900">{prediction.model}</div>
                    </div>
                    <div>
                      <span className="text-gray-600">Processing Time:</span>
                      <div className="font-medium text-gray-900">
                        {(prediction.processingTime / 1000).toFixed(2)}s
                      </div>
                    </div>
                  </div>
                </div>

                {/* Export Options */}
                <div className="flex space-x-3">
                  <button
                    onClick={() => {
                      const data = JSON.stringify(prediction, null, 2)
                      const blob = new Blob([data], { type: 'application/json' })
                      const url = URL.createObjectURL(blob)
                      const a = document.createElement('a')
                      a.href = url
                      a.download = 'sentiment-prediction.json'
                      a.click()
                      toast.success('Results downloaded!')
                    }}
                    className="flex-1 btn-secondary flex items-center justify-center space-x-2"
                  >
                    <Download className="w-4 h-4" />
                    <span>Download</span>
                  </button>
                  
                  <button
                    onClick={() => {
                      navigator.clipboard.writeText(
                        `Sentiment: ${prediction.sentiment} (${(prediction.confidence * 100).toFixed(1)}% confidence)`
                      )
                      toast.success('Result copied to clipboard!')
                    }}
                    className="flex-1 btn-secondary flex items-center justify-center space-x-2"
                  >
                    <Share2 className="w-4 h-4" />
                    <span>Share</span>
                  </button>
                </div>
              </motion.div>
            ) : (
              <motion.div
                initial={{ opacity: 0 }}
                animate={{ opacity: 1 }}
                className="card p-12 text-center text-gray-500"
              >
                <Eye className="w-16 h-16 text-gray-300 mx-auto mb-4" />
                <h3 className="text-xl font-medium text-gray-400 mb-2">
                  Ready for Analysis
                </h3>
                <p className="text-gray-400">
                  Select your input mode, choose a model, and provide data to see predictions
                </p>
              </motion.div>
            )}
          </AnimatePresence>
        </motion.div>
      </div>
    </div>
  )
}
