// Core Types
export interface Model {
  id: string
  name: string
  description: string
  accuracy: number
  f1Score: number
  precision: number
  recall: number
  auc: number
  kappa: number
  params: string
  trainable: string
  trainingTime: string
  isWinner: boolean
  features: string[]
  architecture: string
  color: string
  bgColor: string
  borderColor: string
  textColor: string
}

export interface PredictionResult {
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
    gatingWeights?: {
      textGate: number
      imageGate: number
      fusionWeights: number[]
    }
  }
  metadata?: {
    inputLength?: number
    imageSize?: [number, number]
    hasFace?: boolean
    faceConfidence?: number
  }
}

export interface PredictionRequest {
  text?: string
  image?: File | string
  model: string
  mode: 'text' | 'image' | 'multimodal'
}

// UI State Types
export type InputMode = 'text' | 'image' | 'multimodal'

export interface UIState {
  selectedModel: string
  inputMode: InputMode
  isLoading: boolean
  error: string | null
}

// Research Types
export interface ResearchMetric {
  title: string
  value: string
  subtitle: string
  icon: any // Lucide icon component
  color: string
}

export interface ResearchFinding {
  title: string
  description: string
  impact: 'High' | 'Medium' | 'Low'
  category: string
  icon: any
  details: string[]
}

export interface Publication {
  title: string
  type: string
  status: string
  authors: string
  venue: string
  date: string
  pages: string
  abstract: string
  keywords: string[]
  downloadable: boolean
}

// API Response Types
export interface ApiResponse<T = any> {
  success: boolean
  data: T
  message?: string
  error?: string
}

export interface HealthCheckResponse {
  status: 'healthy' | 'unhealthy'
  timestamp: string
  models: ModelInfo[]
  systemInfo?: {
    gpu: boolean
    memoryUsage: number
    uptime: number
  }
}

export interface ModelInfo {
  id: string
  name: string
  description: string
  accuracy: number
  f1Score: number
  parameters: string
  supportedModes: string[]
  isAvailable: boolean
}

// Animation Types
export interface AnimationVariants {
  initial: any
  animate: any
  exit?: any
  transition?: any
}

// Component Props Types
export interface HeroSectionProps {
  className?: string
}

export interface ModelComparisonProps {
  className?: string
}

export interface PredictionInterfaceProps {
  className?: string
}

export interface ProjectOverviewProps {
  className?: string
}

export interface ResearchHighlightsProps {
  className?: string
}

export interface NavbarProps {
  className?: string
}

export interface FooterProps {
  className?: string
}

// Form Types
export interface ContactForm {
  name: string
  email: string
  subject: string
  message: string
}

export interface FeedbackForm {
  rating: number
  feedback: string
  email?: string
}

// Error Types
export interface AppError {
  message: string
  code?: string
  statusCode?: number
  timestamp: Date
}

export interface ValidationError {
  field: string
  message: string
}

// Configuration Types
export interface AppConfig {
  apiUrl: string
  hfSpaceUrl: string
  appName: string
  appVersion: string
  appDescription: string
  maxFileSize: number
  maxTextLength: number
  supportedImageTypes: string[]
}

// Event Types
export interface AnalyticsEvent {
  event: string
  category: string
  label?: string
  value?: number
  customParameters?: Record<string, any>
}

// Utility Types
export type Optional<T, K extends keyof T> = Omit<T, K> & Partial<Pick<T, K>>
export type RequiredFields<T, K extends keyof T> = T & Required<Pick<T, K>>

// Constants
export const SENTIMENT_LABELS = {
  positive: 'Positive',
  negative: 'Negative',
  neutral: 'Neutral'
} as const

export const SENTIMENT_COLORS = {
  positive: {
    bg: 'bg-green-50',
    text: 'text-green-800',
    border: 'border-green-200',
    icon: 'text-green-500'
  },
  negative: {
    bg: 'bg-red-50',
    text: 'text-red-800',
    border: 'border-red-200',
    icon: 'text-red-500'
  },
  neutral: {
    bg: 'bg-yellow-50',
    text: 'text-yellow-800',
    border: 'border-yellow-200',
    icon: 'text-yellow-500'
  }
} as const

export const MODEL_TYPES = {
  TWO_STAGE: 'two_stage',
  WITH_ATTENTION: 'with_attention',
  FULL_ENHANCED: 'full_enhanced',
  BASIC_FUSION: 'basic_fusion',
  WITH_GATING: 'with_gating'
} as const

export const INPUT_MODES = {
  TEXT: 'text',
  IMAGE: 'image',
  MULTIMODAL: 'multimodal'
} as const

// Type guards
export const isSentiment = (value: string): value is keyof typeof SENTIMENT_LABELS => {
  return value in SENTIMENT_LABELS
}

export const isInputMode = (value: string): value is InputMode => {
  return Object.values(INPUT_MODES).includes(value as InputMode)
}

export const isModelType = (value: string): value is keyof typeof MODEL_TYPES => {
  return Object.values(MODEL_TYPES).includes(value as any)
}

// Default values
export const DEFAULT_MODEL = MODEL_TYPES.TWO_STAGE
export const DEFAULT_INPUT_MODE = INPUT_MODES.MULTIMODAL
export const DEFAULT_CONFIDENCE_THRESHOLD = 0.5
export const DEFAULT_MAX_FILE_SIZE = 10 * 1024 * 1024 // 10MB
export const DEFAULT_MAX_TEXT_LENGTH = 1000

export default {}
